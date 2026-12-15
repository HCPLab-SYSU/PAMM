"""Run PAMM evaluation episodes."""
from __future__ import annotations
import asyncio
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import signal
import subprocess
import sys
import time
import traceback
from urllib.parse import urlsplit
import numpy as np

from pamm_harness.preference_labels import canonical_record
from pamm_harness.settings import REPO_ROOT
from .pamm_config import PREFERENCES, TOOLS
from .pamm_plan import CONDITIONS, read_plan, select
from .pamm_config import briefing as build_pamm_briefing
from .runner import EpisodeContext, EventSink, _probe_mcp_tools, mcp_env_for
from .runtimes.codex import CodexPlannerRuntime, probe_model
from .tools.pamm_client import EnvironmentClient, PolicyClient

SCENES = [(4,'r9311000','FxC'), (4,'r9311007','FxC'), (5,'r9311003','FxG'),
          (5,'r9311008','FxS'), (6,'r9311018','GxS')]
BUDGETS = {4:14000, 5:17000, 6:20000}

def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def source_digest():
    paths = sorted(p for p in REPO_ROOT.glob('pamm_harness/**/*.py') if not p.name.startswith('.'))
    return digest({str(p.relative_to(REPO_ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})

def scene_rows(cfg):
    root = Path(cfg.pamm['eval_root'])
    catalogs = cfg.pamm.get('catalogs') or [str(root/'suites'/'agent40.json')]
    rows = [row for p in catalogs for row in json.loads(Path(p).read_text())['requests']]
    canonical_record(rows)
    for row in rows:
        if row['config'].get('target') not in PREFERENCES:
            raise ValueError(f"Expected a target preference in {row['id']}")
    if cfg.pamm.get('catalog_selection') == 'all':
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate catalog request IDs')
        return rows
    selected = []
    for n, room, conflict in SCENES:
        group = []
        for target in 'FCGS':
            name = f'human-v2-{n}obj-{room}-{conflict}-{target}'
            matches = [r for r in rows if r['id'] == name and r['split'] == 'test']
            if len(matches) != 1:
                raise ValueError(f'Expected one catalog row for {name}, got {len(matches)}')
            group.append(matches[0])
        if len({r['config']['expected_initial_state_id'] for r in group}) != 1:
            raise ValueError('Preference variants have different physical initial states')
        selected.extend(group)
    return selected

def scene_seed(row, base=42):
    initial = row['config']['expected_initial_state_id']
    return int.from_bytes(hashlib.sha256(f'{base}:{initial}'.encode()).digest()[:4], 'big')

def gpu_inventory():
    output = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,memory.free',
                                      '--format=csv,noheader,nounits'], text=True)
    return [dict(zip(('index','memory_mib','utilization','free_mib'),map(int,line.split(',')))) for line in output.splitlines()]

def select_gpu(cfg):
    excluded_path = cfg.pamm.get('excluded_gpus_file')
    excluded = set(json.loads(Path(excluded_path).read_text())['gpus']) if excluded_path else set()
    available = [g for g in gpu_inventory() if g['index'] not in excluded and (g['memory_mib'] < 1024 or (cfg.pamm.get('min_free_gpu_mib') and g.get('free_mib',0) >= cfg.pamm['min_free_gpu_mib'])) and g['utilization'] <= cfg.pamm.get('max_gpu_utilization',4)]
    preferred = int(cfg.pamm['gpu']) if cfg.pamm.get('gpu') is not None else None
    available.sort(key=lambda g:(g['index'] != preferred, g['memory_mib']))
    if not available:
        raise RuntimeError('Waiting for a free, unreserved GPU')
    return available[0]['index']

def launch(cfg, module, arguments, log_path, role, gpu):
    env = cfg.pamm
    script = env['sim_env' if role == 'sim' else 'policy_env']
    python = env['sim_python' if role == 'sim' else 'policy_python']
    cache = REPO_ROOT/'runtime_cache'/role
    cache.mkdir(parents=True, exist_ok=True)
    # Source the site's existing runtime setup in-place; preserve its read-only model caches.
    setup = 'source '+shlex.quote(script)+' && ' if script else ''
    command = setup + ' '.join([
        'export', 'CUDA_VISIBLE_DEVICES='+str(gpu), 'MUJOCO_EGL_DEVICE_ID='+str(gpu),
        'TMPDIR='+shlex.quote(str(cache)), 'XDG_CACHE_HOME='+shlex.quote(str(cache)),
        'PYTHONPATH='+shlex.quote(str(REPO_ROOT))+':"${PYTHONPATH:-}"'])
    command += ' && exec '+shlex.join([python,'-u','-m',module,*map(str,arguments)])
    stream = Path(log_path).open('a')
    process = subprocess.Popen(['bash','-c',command], cwd=REPO_ROOT, stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=True)
    stream.close()
    return process

def stop(process):
    if process and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait()

def recover_owned_environments(output):
    """Close an orphaned simulator only after acquiring this project's writer lock."""
    for path in Path(output).glob('*_*/attempt_*/evaluator/service.json'):
        state=json.loads(path.read_text()); pid=state['pid']
        proc=Path('/proc')/str(pid)
        try:
            args=(proc/'cmdline').read_bytes().decode().split('\0')
            if args[1:3]!=['-u','-m'] or args[3]!='pamm_harness.environment.pamm': continue
            if '--out' not in args or args[args.index('--out')+1]!=str(path.parent): continue
            if os.getpgid(pid)!=pid: continue
            os.killpg(pid,signal.SIGTERM)
            deadline=time.monotonic()+20
            while proc.exists() and time.monotonic()<deadline: time.sleep(.1)
            if proc.exists(): os.killpg(pid,signal.SIGKILL)
            state.update(recovered_at=time.time()); dump(path,state)
        except (OSError,UnicodeError):
            pass

def wait_ready(check, process, timeout=900):
    deadline = time.monotonic()+timeout
    last = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Service exited with {process.returncode}; inspect its log')
        try:
            return check()
        except Exception as exc:
            last = exc
            time.sleep(2)
    raise TimeoutError(f'Service startup timed out: {last}')

def policy_service(cfg):
    policy = PolicyClient(cfg.vla_url)
    own = None
    try:
        metadata = policy.metadata()
        gpu = int(json.loads((REPO_ROOT/'services/policy.json').read_text())['gpu'])
    except (ConnectionError, OSError):
        gpu = select_gpu(cfg)
        directory = REPO_ROOT/'services'; directory.mkdir(exist_ok=True)
        module = {'smolvla': 'pamm_harness.vla.pamm_smolvla', 'groot_n15_mix': 'pamm_harness.vla.pamm_groot_n15'}.get(cfg.pamm['policy_config'], 'pamm_harness.vla.pamm')
        own = launch(cfg,module,['--checkpoint',cfg.pamm['checkpoint'],'--port',urlsplit(cfg.vla_url).port,
                                        '--out', directory],directory/'policy.log','policy',gpu)
        dump(directory/'policy.json',dict(pid=own.pid,gpu=gpu,started=time.time()))
        try:
            metadata = wait_ready(policy.metadata,own)
        except BaseException:
            stop(own); raise
    if metadata.get('checkpoint') != cfg.pamm['checkpoint'] or metadata.get('config') != cfg.pamm['policy_config']:
        stop(own); raise RuntimeError('Policy identity differs from fixed evaluation checkpoint')
    return policy, metadata, gpu, own

def preflight(cfg, with_policy=False, with_planner=True):
    if with_planner:
        from .tools.pamm_action_review import validate_config
        validate_config(cfg.action_review, credentials=True)
    if with_planner and cfg.pamm.get('planner_proxy_url'):
        os.environ['HTTPS_PROXY'] = os.environ['HTTP_PROXY'] = cfg.pamm['planner_proxy_url']
        os.environ['NO_PROXY'] = '127.0.0.1,localhost'
    if with_planner and cfg.pamm.get('codex_bin'):
        os.environ['PAMM_CODEX_BIN'] = cfg.pamm['codex_bin']
        if not Path(cfg.pamm['codex_bin']).with_name('codex-code-mode-host').is_file():
            raise FileNotFoundError('Codex distribution requires its code-mode host sibling')
    rows = scene_rows(cfg)
    report = {'source_sha256':source_digest(), 'scenes':len(rows),
              'paired_initial_states':len({r['config']['expected_initial_state_id'] for r in rows}), 'gpu_inventory':gpu_inventory()}
    if with_planner:
        report.update(tools=_probe_mcp_tools(cfg), planner=probe_model(cfg))
        binary = Path(cfg.pamm['codex_bin'])
        report['codex_binary'] = {'path':str(binary), 'sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),
                                 'version':subprocess.check_output([str(binary),'--version'],text=True).strip()}
        if sorted(report['tools']) != sorted(TOOLS):
            raise RuntimeError('Unexpected MCP tool inventory')
    for key in ('eval_root','helper_root','checkpoint','sim_python','policy_python'):
        if not Path(cfg.pamm[key]).exists() and not (key.endswith('_python') and shutil.which(cfg.pamm[key])):
            raise FileNotFoundError(cfg.pamm[key])
    if with_policy:
        policy, report['policy'], gpu, own = policy_service(cfg)
        report['gpu'] = gpu
        # A deliberately detached service is managed by its recorded PID and reused by eval.
    return report

def baseline(policy, env, task, seed, out, chunk):
    calls = 0; seconds = 0.
    with (out/'baseline.jsonl').open('w') as log:
        observation = env.observe()
        while not bool(observation['done']):
            actions, elapsed = policy.act(observation,task)
            seconds += elapsed; calls += 1
            observation = env.step(actions[:chunk],int(observation['version']),f'baseline-{seed}-{calls}')
            log.write(json.dumps({'call':calls,'step':int(observation['step']),'prompt':task,
                                  'inference_seconds':elapsed})+'\n'); log.flush()
    return {'policy_calls':calls,'inference_seconds':seconds, 'planner_seconds':0}

def harness_episode(cfg, task, preference, directory):
    """Bound the SDK's entire process lifetime, including cancellation and shutdown."""
    directory=Path(directory)
    worker_cfg=replace(cfg,pamm={'chunk':cfg.pamm['chunk']})
    specification=directory/'planner_worker.json'
    dump(specification,{'config':worker_cfg.to_dict(),'task':task,'preference':preference,
                        'directory':str(directory)})
    with (directory/'planner_worker.log').open('w') as stream:
        process=subprocess.Popen([sys.executable,'-u','-m','pamm_harness.planner.pamm_worker',
                                  '--spec',str(specification)],cwd=REPO_ROOT,
                                 stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                                 start_new_session=True)
    dump(directory/'planner_service.json',{'pid':process.pid,'started':time.time()})
    try:
        try:
            process.wait(timeout=cfg.episode_timeout)
        except subprocess.TimeoutExpired:
            raise TimeoutError(f'Planner process exceeded {cfg.episode_timeout}s episode budget') from None
        path=directory/'planner_result.json'
        if not path.exists():
            raise RuntimeError(f'Planner worker exited {process.returncode}; inspect planner_worker.log')
        result=json.loads(path.read_text())
        if result.get('error'): raise RuntimeError(result['error'])
        return result['metrics']
    finally:
        stop(process)

def _run_harness_in_process(cfg, env, task, preference, directory):
    work = directory/'planner'; work.mkdir()
    control_budget = int(env.health()['max_steps'])
    mcp_env = mcp_env_for(cfg,work,instruction=task)
    mcp_env['PAMM_CHUNK'] = str(cfg.pamm['chunk'])
    mcp_env['PAMM_ACTION_REVIEW'] = json.dumps(cfg.action_review)
    mcp_env['PAMM_PREFERENCE'] = preference
    mcp_env['PAMM_PREFERENCE_WEIGHTS'] = json.dumps(cfg.preference_weights)
    context = EpisodeContext(briefing=build_pamm_briefing(task,preference,cfg.preference_weights,control_budget),
        first_prompt='Observe both cameras, establish the useful object relations, and carry out the task with the preference.',
        model=cfg.model,max_turns=cfg.max_turns,
        effort=cfg.effort,mcp_env=mcp_env,workdir=work,timeout=cfg.episode_timeout)
    dump(work/'input.json',{'task':task,'preference':preference,'weights':cfg.preference_weights,
                          'briefing':context.briefing,'model':cfg.model,'effort':cfg.effort,
                          'control_budget':control_budget})
    runtime = CodexPlannerRuntime(); runtime.prepare(cfg)
    sink = EventSink(work/'trajectory.jsonl')
    tick = time.monotonic()
    async def run():
        return await asyncio.wait_for(runtime.run(context,sink),cfg.episode_timeout)
    try:
        outcome = asyncio.run(run())
        result = {'planner_outcome':asdict(outcome),'planner_wall_seconds':time.monotonic()-tick,
                  'tool_calls':sink.tool_calls}
        dump(work/'outcome.json',result)
        if outcome.error:
            raise RuntimeError(outcome.error)
        log = work/'harness.jsonl'
        if not sink.tool_calls:
            raise RuntimeError('Planner ended without executing registered MCP tools; inspect raw runtime events')
        records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        policy_seconds = sum(r['inference_seconds'] for r in records if r['kind']=='policy_commit')
        starts = {}; intervals = []
        for event in map(json.loads,(work/'trajectory.jsonl').read_text().splitlines()):
            if event['kind']=='tool_use': starts[event['id']]=event['t']
            elif event['kind']=='tool_result' and event['tool_use_id'] in starts:
                intervals.append((starts[event['tool_use_id']],event['t']))
        tool_seconds = 0.; covered_until = 0.
        for begin,end in sorted(intervals):
            tool_seconds += max(0,end-max(begin,covered_until)); covered_until=max(covered_until,end)
        result.update(policy_calls=sum(r['kind']=='policy_commit' for r in records),
                      inference_seconds=policy_seconds,
                      tool_seconds=tool_seconds,
                      planner_seconds=max(0,result['planner_wall_seconds']-tool_seconds))
        return result
    finally:
        sink.close()

def one_attempt(cfg,row,condition,out,gpu,policy,steps=None):
    private = out/'evaluator'; private.mkdir(parents=True)
    dump(private/'request.json',row)
    control_budget = steps or BUDGETS[row['config']['n_tidy']]
    args = ['--row',private/'request.json','--out',private,'--eval-root',cfg.pamm['eval_root'],
            '--helper-root',cfg.pamm['helper_root'],'--port',urlsplit(cfg.env_url).port,'--steps',control_budget]
    if not cfg.pamm.get('video',True): args.append('--no-video')
    for option in ('metrics', 'spl', 'ne', 'export'):
        if cfg.pamm.get(option, option == 'metrics'): args.append('--'+option)
    if cfg.pamm.get('spl_cache'): args.extend(['--spl-cache', cfg.pamm['spl_cache']])
    if cfg.preference_weights:
        args.extend(['--metric-weights', ','.join(str(cfg.preference_weights[k]) for k in 'FCGS')])
    # An occupied environment port belongs to another episode; ownership stays explicit.
    import socket
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',urlsplit(cfg.env_url).port)) == 0:
            raise RuntimeError('Environment port already in use')
    process = launch(cfg,'pamm_harness.environment.pamm',args,private/'environment.log','sim',gpu)
    dump(private/'service.json',dict(pid=process.pid,started=time.time(),output=str(private)))
    env = EnvironmentClient(cfg.env_url)
    initialized = False
    failure = None
    metrics = {}
    policy_started = None
    try:
        health = wait_ready(env.health,process)
        initialized = True
        seed = scene_seed(row,cfg.pamm.get('seed',42))
        policy_started = time.time()
        policy.reset(seed)
        task = cfg.task_instruction or health['task']
        preference = cfg.preference_instruction or PREFERENCES[row['config']['target']]
        dump(out/'input.json',{'condition':condition,'task':task,'preference':preference if condition=='harness' else '',
                              'weights':cfg.preference_weights if condition=='harness' else None,
                              'policy_seed':seed,'physical_initial_state_id':row['config']['expected_initial_state_id'],
                              'control_budget':control_budget})
        if condition == 'baseline':
            metrics = baseline(policy,env,task,seed,out,cfg.pamm['chunk'])
        else:
            metrics = harness_episode(cfg,task,preference,out)
    except Exception as exc:
        failure = {'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
    finally:
        try:
            if initialized:
                metrics.update(env.finalize())
        except Exception as exc:
            final_error = {'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
            if failure: failure['finalization_error'] = final_error
            else: failure = final_error
        finally:
            stop(process)
    audit = REPO_ROOT/'services/policy_audit.jsonl'
    if policy_started and audit.exists():
        entries = [json.loads(line) for line in audit.read_text().splitlines()]
        entries = [entry for entry in entries if entry['time']>=policy_started]
        (out/'policy_audit.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in entries))
        encoded = [e for e in entries if 'token_count' in e]
        metrics['prompt_encoding'] = {'calls':len(encoded),
            'max_tokens':max((e['token_count'] for e in encoded),default=0),
            'filled_token_windows':sum(e['token_count']>=e['token_shape'][-1] for e in encoded)}
    from .tools.pamm_action_review import review_metrics
    log = out/'planner/harness.jsonl'
    review_events = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    metrics.update(review_metrics(review_events, condition=='harness' and cfg.action_review.get('enabled',False)))
    metrics.update(condition=condition,status='infrastructure_error' if failure else 'completed', error=failure)
    dump(out/'report.json',metrics)
    return metrics

def run(cfg,conditions=('baseline','harness'),indices=None,steps=None):
    rows = scene_rows(cfg)
    conditions, chosen = select(conditions, indices, len(rows))
    out = Path(cfg.output_root); out.mkdir(parents=True,exist_ok=True)
    with (REPO_ROOT/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        recover_owned_environments(out)
        existing = (out/'manifest.json').exists()
        manifest = {'schema':'pamm-paired/1','config':cfg.to_dict(),'source_sha256':source_digest(),
                    'scene_configs_sha256':digest(rows),'requests':[r['id'] for r in rows],
                    'steps_override':steps}
        fingerprint = digest(manifest); manifest['fingerprint'] = fingerprint
        if (out/'manifest.json').exists():
            if json.loads((out/'manifest.json').read_text())['fingerprint'] != fingerprint:
                raise RuntimeError('Resume configuration/source differs; choose a new output directory')
        else:
            dump(out/'manifest.json',manifest)
        dump(out/'case_index.json', {'cases':[{'id':r['id'], 'index':i,
                                          'cohort':r.get('group', r.get('split','all'))} for i,r in enumerate(rows)]})
        plan = read_plan(out) if existing else {c: [] for c in CONDITIONS}
        for condition in conditions:
            plan[condition] = sorted(set(plan[condition]) | set(chosen))
        dump(out/'evaluation_plan.json', plan)
        pending = [out/f'{i:02d}_{c}'/'report.json' for i in chosen for c in conditions]
        if all(p.exists() and json.loads(p.read_text())['status']=='completed' for p in pending):
            return summarize(out)
        dump(out/'preflight.json',preflight(cfg,with_planner='harness' in conditions))
        policy, metadata, gpu, own_policy = policy_service(cfg)
        dump(out/'policy.json',metadata)
        try:
            for index,row in enumerate(rows):
                if index not in chosen: continue
                for condition in conditions:
                    episode = out/f'{index:02d}_{condition}'
                    report_path = episode/'report.json'
                    if report_path.exists() and json.loads(report_path.read_text())['status']=='completed':
                        continue
                    episode.mkdir(exist_ok=True)
                    attempts = sorted(episode.glob('attempt_*'))
                    # Every retry starts a new simulator, seeded policy, memory and Codex thread.
                    for attempt in range(len(attempts),len(attempts)+int(cfg.pamm.get('max_attempts',3))):
                        target = episode/f'attempt_{attempt+1:02d}'; target.mkdir()
                        print(json.dumps({'event':'episode_start','index':index,'request':row['id'],
                                          'condition':condition,'attempt':attempt+1,'gpu':gpu}),flush=True)
                        report = one_attempt(cfg,row,condition,target,gpu,policy,steps)
                        report.update(index=index,attempt=attempt+1,fingerprint=fingerprint,
                                      request=row['id'],policy_seed=scene_seed(row,cfg.pamm.get('seed',42)))
                        dump(report_path,report)
                        summarize(out)
                        print(json.dumps({'event':'episode_end','index':index,'condition':condition,
                                          'status':report['status'],'steps':report.get('steps'),
                                          'success':report.get('success'),'error':report.get('error')}),flush=True)
                        if report['status']=='completed': break
                        time.sleep(10)
                    else:
                        raise RuntimeError(f'Infrastructure attempts exhausted for {index} {condition}')
        finally:
            # Leave an explicitly pre-started policy service under its existing owner.
            stop(own_policy)
    return summarize(out)

def summarize(directory):
    directory = Path(directory)
    reports = [json.loads(p.read_text()) for p in sorted(directory.glob('*_*/report.json'))]
    groups = {}
    for condition in ('baseline','harness'):
        selected = [r for r in reports if r['status']=='completed' and r['condition']==condition]
        def avg(key):
            values = [r[key] for r in selected if isinstance(r.get(key),(int,float))]
            return sum(values)/len(values) if values else None
        groups[condition] = {'completed':len(selected),'SR':avg('success'),'Clean_SR':avg('clean_success'),
            'home_ratio':sum(r['homes'] for r in selected)/sum(r['objects'] for r in selected) if selected else None,
            **{k:avg(k) for k in ('steps','takes','repeated_picks','base_travel_m','eef_travel_m',
                                 'severe_events','policy_calls','inference_seconds','planner_seconds')},
        }
        groups[condition].update({key:sum(r.get(key,0) for r in selected) for key in
            ('action_review_calls','action_review_adjustments','action_review_fallbacks','action_review_seconds')})
    for condition, group in groups.items():
        selected = [r for r in reports if r['status']=='completed' and r['condition']==condition]
        group['evaluation_metrics'] = {}
        for key in ('ISR', 'CSR', 'SPL', 'NE', 'PS', 'PC'):
            metrics = [r.get('metrics', {}) for r in selected]
            if key in ('PS', 'PC'):
                metrics = [m.get('paper', {}) for m in metrics]
            values = [m.get(key) for m in metrics]
            valid = [v for v in values if isinstance(v,(int,float)) and np.isfinite(v)]
            group['evaluation_metrics'][key] = dict(mean=sum(valid)/len(valid) if valid else None, valid_episodes=len(valid), episodes=len(selected))
    paired = []
    plan = read_plan(directory)
    for index in sorted(set(plan['baseline']) & set(plan['harness'])):
        pair = {r['condition']:r for r in reports if r['status']=='completed' and r['index']==index}
        if len(pair)==2:
            base,harness=pair['baseline'],pair['harness']
            paired.append({'index':index,'request':base['request'],
                           'policy_seed_equal':base['policy_seed']==harness['policy_seed'],
                           'success_delta':int(harness['success'])-int(base['success']),
                           'homes_delta':harness['homes']-base['homes'],
                           'steps_delta':harness['steps']-base['steps']})
    summary = {'schema':'pamm-summary/1','expected':sum(map(len,plan.values())),'expected_by_condition':{c:len(v) for c,v in plan.items()},'completed':sum(g['completed'] for g in groups.values()),
               'conditions':groups,'infrastructure_errors':sum(r['status']!='completed' for r in reports),
               'paired':paired,'reports':reports}
    dump(directory/'summary.json',summary)
    return {k:v for k,v in summary.items() if k!='reports'}
