"""Operator-facing physical facts, independent of guidance and preference scores."""
from .asset_semantics import display_name


def annotate_feedback(env):
    """Short operator facts for the annotate-only policy: nothing here blocks."""
    events = getattr(env, 'quality_events', [])
    end = getattr(env, 'end_reason', None)
    finished = bool(getattr(env, '_terminated', False) or getattr(env, '_truncated', False))
    alerts = []
    def add(code, title, advice, level='warning'):
        alerts.append(dict(code=code, title=title, advice=advice, level=level))
    if finished:
        if end == 'success':
            add(end, '全部物品已稳定归位', '可以保存并结束本条。', 'info')
        elif end == 'step_limit':
            add(end, '已到步数上限', '保存当前结果，或回退后重做。', 'stop')
        else:
            add(end or 'technical_stop', '仿真异常，已停止', '回退到异常之前的关键点再继续。', 'stop')
    recent = [e for e in events if env.steps - e.get('step', 0) < 80]
    moved = next((e for e in reversed(recent) if e['kind'] == 'home_fixture_moved'), None)
    if moved and not finished:
        add('home_fixture_moved', '目标抽屉被推动了', '可能挡住放置；必要时回退到推动之前。')
    if any(e['kind'] == 'drop' for e in recent) and not finished:
        add('drop', '物品脱手', '落在归位处会照常计为归位；否则重新抓取或回退。', 'info')
    held = getattr(env.observer, 'held', None)
    handled = held or getattr(env.observer, 'last_held', None)
    focus = handled or (env._request[1] if getattr(env, '_request', None) else None)
    state = getattr(env, 'states', {}).get(focus, {})
    spec = getattr(env, 'specs', {}).get(focus, {})
    name = display_name(spec.get('asset_variant'), spec.get('asset')) if focus else ''
    if held:
        support = f'{name}：已接触支撑面，可以松爪。' if state.get('supported') else f'{name}：持物中，尚未接触支撑面。'
    elif not handled:
        # Nothing has been picked up yet: an untouched object is trivially "released and stable".
        support = f'{name}：还没抓起。' if focus else ''
    elif state.get('released') and state.get('stable'):
        support = f'{name}：已稳定放下' + ('，已归位。' if state.get('home') else '（未归位）。')
    elif focus:
        support = f'{name}：未抓起。'
    else:
        support = ''
    flags = (getattr(env, 'quality', {}) or {}).get('flags') or []
    return dict(schema='mm-human-feedback/2', policy='annotate_v2', alerts=alerts, support=support,
        history='', flags=flags, end_reason=end, recovery_step=None)


def feedback(env):
    if getattr(getattr(env, 'ctrl', None), '_human_contact_response', None) == 'annotate_v2':
        return annotate_feedback(env)
    quality = getattr(env, 'quality', {})
    events = getattr(env, 'quality_events', [])
    end = getattr(env, 'end_reason', None)
    finished = bool(getattr(env, '_terminated', False) or getattr(env, '_truncated', False))
    alerts = []
    def add(code, title, advice, level='warning'):
        alerts.append(dict(code=code, title=title, advice=advice, level=level))
    recoverable = {'furniture_disturbance', 'furniture_guard_before_action', 'severe_penetration'}
    if finished:
        if end in recoverable:
            add(end, '接触保护已触发，操作已停止',
                '点击“回退到停止前一步”，继续后轻抬或反向撤离。', 'stop')
        elif end == 'success':
            add(end, '全部物品已确认稳定归位', '请保存当前分支；需要修改可暂停回退。', 'info')
        elif end == 'step_limit':
            add(end, '已达到本次采集步数上限', '保存当前结果或回退重做；如需继续练习请新建会话。', 'stop')
        else:
            add(end or 'technical_stop', '仿真异常，当前操作已停止',
                '不要继续施加动作。保存已有记录并回退到异常前关键点；重复出现请联系维护人员。', 'stop')
    watch = getattr(env.ctrl, '_furniture_watch', {})
    row = watch.get('step') or {}
    latch = watch.get('latch')
    if latch and not finished:
        add('furniture_disturbance', '检测到家具受碰撞或位置改变，可继续手动修正',
            '松开移动键，停止下压或向前顶；用精细模式略微抬起，再反向撤离。家具不会自动复位，质量异常已记录。')
    depth = quality.get('collision_depth_m') or 0.
    if depth > .005 and not finished:
        add('severe_penetration', '机械臂或持物接触过深',
            '松开运动键，沿刚才运动的反方向小幅退开；仍卡住可暂停并回退到接触前关键点。')
    elif depth > 0 and not latch and not finished:
        add('contact', '检测到机械臂或持物接触',
            '放慢操作，检查侧视图；不要持续顶住。可用 Shift 精细调整，必要时抬起或反向撤离。', 'info')
    recent_drop = next((e for e in reversed(events) if e.get('kind') == 'drop'), None)
    if recent_drop and env.steps - recent_drop.get('step', 0) < 60 and not finished:
        add('drop', '物品掉落或失去稳定抓持', '松开运动键，确认实际物品位置；可重新抓取，或暂停回退到合爪前。')
    held = getattr(env.observer, 'held', None)
    last = getattr(env.observer, 'last_held', None)
    focus = held or last or (env._request[1] if getattr(env, '_request', None) else None)
    untouched = not (held or last)
    state = getattr(env, 'states', {}).get(focus, {})
    spec = getattr(env, 'specs', {}).get(focus, {})
    name = display_name(spec.get('asset_variant'), spec.get('asset')) if focus else ''
    support_contacts = [hit for hit in row.get('contacts', {}).values() if hit.get('task_support')]
    supported = bool(state.get('supported'))
    contact_support = supported or bool(held == focus and support_contacts)
    if held:
        if contact_support:
            support = f'{name}：仍在夹爪中，检测到支撑接触。停止下压；确认落点后张爪，撤离并等待稳定。'
        else:
            support = f'{name}：持物中，尚未检测到支撑接触。用 Shift 缓慢下降；不能据此判断离底部还有多少厘米。'
    elif untouched and focus:
        support = f'{name}：还没抓起。对准后缓慢下探；持物接触支撑面时会在此提示。'
    elif state.get('released') and state.get('stable'):
        support = f'{name}：已释放并稳定受支撑。可撤开夹爪；是否归位以物品状态栏为准。'
    elif focus:
        support = f'{name}：尚未确认稳定抓起或稳定放置。检查实际接触，缓慢调整。'
    else:
        support = '对准后缓慢下探；持物接触支撑面时会在此提示。Shift 精细调整，P 暂停。'
    last_event = next((e for e in reversed(events) if e.get('kind') in recoverable | {'drop', 'invalid_physics'}), None)
    labels = dict(furniture_disturbance='家具扰动', furniture_guard_before_action='旧家具保护停止',
        severe_penetration='过深接触', drop='掉落', invalid_physics='仿真异常')
    history = (f"最近异常：第 {last_event['step']} 步 {labels[last_event['kind']]}；保留质量记录，继续操作不代表通过筛选。" if last_event else '')
    return dict(schema='mm-human-feedback/1', policy=getattr(env, 'human_contact_response', 'strict'),
        alerts=alerts, support=support, history=history, end_reason=end,
        recovery_step=max(0, env.steps-1) if finished and end in recoverable and env.steps else None)
