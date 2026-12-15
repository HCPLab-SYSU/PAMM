#!/usr/bin/env python3
"""Operate a PAMM collection session from the command line. The client maintains a WebSocket
connection and exposes the current state, camera frames and assist commands through its local
socket. See docs/AGENT_GUIDE.md for usage.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

VERSION = 'mmagent/1'


# ---------------------------------------------------------------- minimal WebSocket client (RFC 6455)
class WebSocket:
    def __init__(self, url, timeout=20.):
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != 'ws':
            raise ValueError('only ws:// URLs are supported')
        host, port = parts.hostname, parts.port or 80
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        path = parts.path + ('?' + parts.query if parts.query else '')
        request = (f'GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n'
                   f'Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n')
        self.sock.sendall(request.encode())
        head = b''
        while b'\r\n\r\n' not in head:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError('handshake closed')
            head += chunk
        header, self.buffer = head.split(b'\r\n\r\n', 1)
        if b' 101 ' not in header.split(b'\r\n')[0]:
            raise ConnectionError('handshake refused: ' + header.split(b'\r\n')[0].decode(errors='replace'))
        accept = base64.b64encode(hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
        if accept not in header:
            raise ConnectionError('bad handshake accept key')
        self.sock.settimeout(None)
        self.write_lock = threading.Lock()
        self.closed = False

    def _read(self, n):
        while len(self.buffer) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError('connection closed')
            self.buffer += chunk
        data, self.buffer = self.buffer[:n], self.buffer[n:]
        return data

    def _send_frame(self, opcode, payload):
        header = bytes([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header += bytes([0x80 | n])
        elif n < 65536:
            header += bytes([0x80 | 126]) + struct.pack('!H', n)
        else:
            header += bytes([0x80 | 127]) + struct.pack('!Q', n)
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        with self.write_lock:
            self.sock.sendall(header + mask + masked)

    def send_json(self, message):
        self._send_frame(0x1, json.dumps(message, ensure_ascii=False).encode())

    def receive(self):
        """Next text message (str); answers pings; None when the peer closed."""
        message = b''
        while True:
            b0, b1 = self._read(2)
            fin, opcode, n = b0 & 0x80, b0 & 0x0F, b1 & 0x7F
            if n == 126:
                n = struct.unpack('!H', self._read(2))[0]
            elif n == 127:
                n = struct.unpack('!Q', self._read(8))[0]
            mask = self._read(4) if b1 & 0x80 else None
            payload = self._read(n)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode == 0x8:
                self.closed = True
                return None
            if opcode in (0x1, 0x2):
                message = payload
            elif opcode == 0x0:
                message += payload
            if fin:
                return message.decode('utf-8', errors='replace')

    def close(self):
        try:
            self._send_frame(0x8, b'')
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        self.closed = True


# ---------------------------------------------------------------- HTTP
def http_json(server, path, token, body=None, timeout=60.):
    request = urllib.request.Request(server.rstrip('/') + path, method='POST' if body is not None else 'GET',
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f'HTTP {exc.code}: {exc.read().decode(errors="replace")[:500]}') from None


# ---------------------------------------------------------------- daemon
class Daemon:
    """Holds the control connection of one session; serves CLI requests on WORK/ctl.sock."""

    def __init__(self, work, server, token, session, name, model):
        self.work, self.server, self.token, self.session = Path(work), server, token, session
        self.name, self.model = name, model
        self.lock = threading.Condition()
        self.status, self.frame, self.frame_time = {}, None, 0.
        self.replies, self.errors, self.events = {}, [], []
        self.counts, self.last_seen = {}, {}
        self.seq = 0
        self.ws = None
        self.lease = None
        self.identified = False
        self.stopping = False
        self.retake, self.retakes, self.handed_back = False, 0, False
        self.idle_release = float(os.environ.get('MMAGENT_IDLE_RELEASE') or 1200.)
        self.last_request = time.time()
        self.log = open(self.work / 'events.jsonl', 'a', encoding='utf-8')

    def note(self, event, **data):
        row = dict(data)
        row.update(t=round(time.time(), 2), event=event)
        self.log.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
        self.log.flush()

    # -- connection
    def connect(self, watch=False):
        url = self.server.replace('http://', 'ws://').rstrip('/') + '/ws?' + urllib.parse.urlencode(
            dict(session=self.session, role='watch', stream='state') if watch else
            dict(session=self.session, role='control', stream='all', fps='2'))
        self.ws = WebSocket(url)
        self.ws.send_json(dict(type='auth', token=self.token, nickname=self.name, operator=self.name,
                               takeover=not watch))
        self.identified = False
        threading.Thread(target=self.reader, args=(self.ws,), daemon=True).start()
        self.note('connected', session=self.session, role='watch' if watch else 'control')

    def reader(self, ws):
        while not self.stopping:
            try:
                text = ws.receive()
            except (OSError, ConnectionError) as exc:
                self.note('disconnected', error=str(exc))
                break
            if text is None:
                self.note('closed_by_server')
                break
            try:
                message = json.loads(text)
                self.handle(message)
            except Exception as exc:
                self.note('reader_error', error=repr(exc)[:300])
        with self.lock:
            if self.ws is ws:
                self.ws = None
            self.lock.notify_all()

    def handle(self, message):
        kind = message.get('type')
        with self.lock:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            self.last_seen[kind] = round(time.time(), 1)
            if isinstance(message.get('status'), dict):
                revision = message['status'].get('status_revision', 0)
                if revision >= self.status.get('status_revision', -1):
                    # The server tells each connection its role next to (not inside) the status.
                    self.status = dict(message['status'], role=message.get('role', self.status.get('role')))
                    if self.lost_own_lease(self.status):
                        self.retake = True
            if kind == 'frame':
                self.frame, self.frame_time = message, time.time()
            elif kind == 'lease':
                self.lease = message.get('granted')
                if message.get('connection') is None and self.lease is False:
                    self.identified = False
                self.note('lease', granted=self.lease, message=message.get('message'))
            elif kind == 'error':
                self.errors.append(dict(t=time.time(), command=message.get('command'), message=message.get('message'),
                                        code=message.get('code')))
                self.note('error', command=message.get('command'), message=message.get('message'))
                if message.get('code') == 'lease_lost' and self.identified and not self.handed_back:
                    self.retake = True
            elif kind in ('identified', 'agent_state', 'exported', 'handed_off', 'closed', 'closing', 'failed',
                          'suspended'):
                self.replies[kind] = dict(message, received=time.time())
                if kind == 'handed_off':
                    self.handed_back = True
                if kind != 'agent_state':
                    self.note(kind, **{k: v for k, v in message.items() if k not in ('status', 'state', 'manifest')})
            self.lock.notify_all()

    def send(self, message):
        with self.lock:
            if message.get('type') != 'heartbeat':
                message = dict(message, seq=self.seq)
                self.seq += 1
            ws = self.ws
        if ws is None:
            raise ConnectionError('not connected')
        ws.send_json(message)
        if message.get('type') != 'heartbeat':
            self.note('sent', message={k: v for k, v in message.items() if k != 'action'})
        return message

    def heartbeat(self):
        while not self.stopping:
            try:
                if self.ws is not None:
                    self.ws.send_json(dict(type='heartbeat'))
            except OSError:
                pass
            time.sleep(.5)

    def lost_own_lease(self, status):
        """This connection was the controller and lost the lease with nobody else taking the scene."""
        bg = status.get('background') if isinstance(status.get('background'), dict) else {}
        return bool(self.identified and not self.handed_back and status.get('role') == 'watch'
                    and status.get('operator') == self.name and bg.get('state') != 'running'
                    and not status.get('initializing'))

    def recover(self):
        """Ask the server to load a saved (suspended or parked-on-disk) session; True when it is or will be live."""
        try:
            http_json(self.server, '/api/sessions/%s/recover' % self.session, self.token, {})
            self.note('recover_requested')
            return True
        except RuntimeError as exc:
            text = str(exc)
            self.note('recover_refused', error=text[:300])
            return 'already alive' in text

    def keep_connected(self):
        failures = down = 0
        while not self.stopping:
            if (self.identified and not self.handed_back and self.idle_release > 0
                    and time.time() - self.last_request > self.idle_release):
                self.note('idle_release', idle_s=round(time.time() - self.last_request))
                self.stopping = True
                if self.ws is not None:
                    self.ws.close()
                break
            if self.retake and self.ws is not None:
                self.retake = False
                self.retakes += 1
                self.note('retake', attempt=self.retakes)
                if self.retakes > 20:
                    self.note('retake_limit')
                    self.stopping = True
                    break
                ws, self.ws, self.identified = self.ws, None, False
                try:
                    ws.close()
                except Exception:
                    pass
            if self.ws is None or not self.identified:
                with self.lock:
                    done = self.replies.get('closed') or self.replies.get('failed')
                if done:
                    self.note('session_ended')
                    self.stopping = True
                    break
                try:
                    if self.handed_back:
                        if self.ws is None:
                            self.connect(watch=True)
                        time.sleep(1.)
                        continue
                    if self.ws is None:
                        self.identified = False
                        self.connect()
                    self.ensure_identity(timeout=900.)
                    failures = down = 0
                except Exception as exc:
                    # The server not answering at all (restarting: refused, timed out) has its own, longer budget
                    # than refusals from a running server (404 while a saved scene loads, no lease).
                    unreachable = isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)) or any(
                        t in str(exc) for t in ('Connection refused', 'timed out', 'Connection reset', 'Errno 111'))
                    if unreachable:
                        down += 1
                    else:
                        failures += 1
                    self.note('connect_failed', error=str(exc), attempt=failures, unreachable=down)
                    if '404' in str(exc):
                        # The scene is saved on disk, not loaded: ask the server to load it.
                        self.recover()
                    if failures > 30 or down > 120:
                        self.note('connect_gave_up', failures=failures, unreachable=down)
                        self.stopping = True
                        break
                    time.sleep(min(30., 2. * (down if unreachable else failures)))
            time.sleep(.5)

    def ready(self):
        status = self.status
        return bool(status) and not status.get('initializing') and status.get('role') == 'control'

    def ensure_identity(self, timeout):
        """Wait for the scene and the lease, then identify as an agent and stop automatic chaining."""
        deadline = time.time() + timeout
        with self.lock:
            while not self.ready() and time.time() < deadline and self.ws is not None:
                self.lock.wait(1.)
        if not self.ready():
            raise RuntimeError('scene not ready or no control lease (status: %s)' % json.dumps(
                {k: self.status.get(k) for k in ('initializing', 'role', 'busy_reason')}, ensure_ascii=False))
        self.replies.pop('identified', None)
        self.send(dict(type='identify', kind='agent', model=self.model))
        if not self.wait_reply('identified', 20.):
            raise RuntimeError('the server rejected the agent identity')
        self.send(dict(type='auto_chain', enabled=False))
        if not self.identified:
            self.last_request = time.time()  # loading a large scene does not consume the operator's idle interval
        self.identified = True
        self.note('identified', name=self.name, model=self.model)

    def wait_reply(self, kind, timeout, since=None):
        deadline = time.time() + timeout
        with self.lock:
            while time.time() < deadline:
                reply = self.replies.get(kind)
                if reply and (since is None or reply['received'] >= since):
                    return reply
                self.lock.wait(.5)
        return None

    # -- CLI requests
    def serve(self):
        path = self.work / 'ctl.sock'
        if path.exists():
            path.unlink()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        os.chmod(path, 0o600)
        server.listen(8)
        server.settimeout(1.)
        while not self.stopping:
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            threading.Thread(target=self.answer, args=(connection,), daemon=True).start()
        server.close()
        if path.exists():
            path.unlink()

    def answer(self, connection):
        try:
            data = b''
            while not data.endswith(b'\n'):
                chunk = connection.recv(65536)
                if not chunk:
                    break
                data += chunk
            request = json.loads(data.decode())
            try:
                result = self.dispatch(request)
            except Exception as exc:
                result = dict(ok=False, error=f'{type(exc).__name__}: {exc}')
            connection.sendall((json.dumps(result, ensure_ascii=False) + '\n').encode())
        finally:
            connection.close()

    def errors_since(self, since, command=None):
        with self.lock:
            return [e for e in self.errors if e['t'] >= since and (command is None or e.get('command') in (command, None))]

    def dispatch(self, request):
        op = request.get('op')
        if op != 'ping' or request.get('activity'):
            self.last_request = time.time()
        if op == 'ping':
            return dict(ok=True, status=summary(self.status), connected=self.ws is not None, identified=self.identified,
                        received=self.counts, last_seen=self.last_seen, now=round(time.time(), 1))
        if not self.identified and op not in ('stop',):
            raise RuntimeError('not ready yet: no identified control connection (see events.jsonl)')
        if op == 'state':
            since = time.time()
            self.send(dict(type='agent_state', candidates=bool(request.get('candidates'))))
            reply = None
            for _ in range(120):
                reply = self.wait_reply('agent_state', 1., since)
                errors = self.errors_since(since, 'agent_state')
                if reply is not None or errors:
                    break
            if reply is None:
                raise RuntimeError('no agent_state reply: %s' % lease_hint(self.errors_since(since)))
            return dict(ok=True, state=reply['state'], status=summary(self.status))
        if op == 'frames':
            since = time.time() + float(request.get('settle', .6))
            deadline = since + 20.
            with self.lock:
                while self.frame_time < since and time.time() < deadline:
                    self.lock.wait(.5)
                frame = self.frame
            if frame is None:
                raise RuntimeError('no camera frame received yet')
            return dict(ok=True, views={k: frame[k] for k in ('base', 'wrist', 'top', 'side') if k in frame},
                        step=(frame.get('status') or {}).get('step'))
        if op == 'send':
            since = time.time()
            with self.lock:
                before = json.dumps(self.status.get('last_assist'), sort_keys=True)
            message = self.send(request['message'])
            wait = request.get('wait')
            result = dict(ok=True, sent=message.get('type'), seq=message.get('seq'))
            if wait:
                result.update(self.wait_done(since, message, float(request.get('timeout', 600.)), wait, before))
            else:
                time.sleep(.3)
                errors = self.errors_since(since, message.get('type'))
                if errors:
                    result.update(ok=False, error=lease_hint(errors[-1]['message']))
            result['status'] = summary(self.status)
            return result
        if op == 'stop':
            self.stopping = True
            if self.ws is not None:
                self.ws.close()
            return dict(ok=True)
        raise ValueError('unknown op')

    def wait_done(self, since, message, timeout, wait, before=None):
        """Wait until the command has visibly finished: an assist ended, TAS steps ran, a reply arrived."""
        deadline = time.time() + timeout
        kind = message.get('type')
        started = False
        while time.time() < deadline:
            errors = self.errors_since(since, kind)
            if errors:
                return dict(ok=False, error=lease_hint(errors[-1]['message']))
            if wait == 'reply':
                reply = self.wait_reply(request_reply(kind), 1., since)
                if reply:
                    return dict(reply={k: v for k, v in reply.items() if k not in ('status',)})
                continue
            with self.lock:
                status = dict(self.status)
            if kind == 'assist':
                if status.get('assist'):
                    started = True
                elif status.get('paused') and (started or json.dumps(status.get('last_assist'), sort_keys=True) != before):
                    if time.time() - since > .8:
                        return dict(outcome=status.get('last_assist'))
            elif kind == 'step':
                if status.get('pending_steps', 1) == 0 and status.get('paused') and time.time() - since > .8:
                    return dict(step=status.get('step'))
            elif kind == 'seek':
                # Return once the jump has happened, not with the step from before it.
                if status.get('step') == message.get('step') and not status.get('busy') and time.time() - since > .5:
                    return dict(step=status.get('step'))
            elif time.time() - since > 1.5:
                return {}
            with self.lock:
                self.lock.wait(.5)
        return dict(ok=False, error='timeout waiting for %s' % kind)


def lease_hint(message):
    if '没有控制权' in str(message):
        return (str(message) + '（守护进程会在几秒内自动重新接管；用 status 确认 role 是 control 后重发这条命令。'
                '若 operator 已是别人，说明有人接手了，停止操作）')
    return message


def request_reply(kind):
    return dict(export='exported', background='handed_off', close='closed').get(kind, kind)


def summary(status):
    """The parts of the browser status that matter to an operator, compact."""
    if not status:
        return {}
    keys = ('session_id', 'operator', 'step', 'paused', 'pause_reason', 'pending_steps', 'finished', 'homed',
            'objects', 'branch_id', 'control_connected', 'busy_reason', 'initializing', 'role')
    out = {k: status.get(k) for k in keys if k in status}
    rec = status.get('assist_recommendation') or {}
    out['recommendation'] = {k: rec.get(k) for k in ('name', 'kind', 'params', 'label', 'reason', 'object')} if rec else None
    if status.get('assist'):
        a = status['assist']
        out['running_assist'] = {k: a.get(k) for k in ('kind', 'phase', 'steps')}
    if status.get('last_assist'):
        a = status['last_assist']
        out['last_assist'] = {k: a.get(k) for k in ('kind', 'outcome', 'steps', 'detail')}
    bg = status.get('background') or status.get('last_background')
    if bg:
        out['background'] = {k: bg.get(k) for k in ('state', 'code', 'reason', 'homed', 'parked_step')}
    return out


def run_daemon(args):
    work = Path(args.dir)
    token = os.environ.get('MMAGENT_TOKEN') or ''
    daemon = Daemon(work, args.server, token, args.session, args.name, args.model)
    threading.Thread(target=daemon.heartbeat, daemon=True).start()
    threading.Thread(target=daemon.keep_connected, daemon=True).start()
    try:
        daemon.serve()
    finally:
        daemon.stopping = True
        if daemon.ws is not None:
            daemon.ws.close()
        daemon.note('daemon_exit')


# ---------------------------------------------------------------- CLI side
def call(work, request, timeout=900.):
    path = Path(work) / 'ctl.sock'
    if not path.exists():
        raise SystemExit(f'no daemon in {work} (run "start" first)')
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(timeout)
    connection.connect(str(path))
    connection.sendall((json.dumps(request) + '\n').encode())
    data = b''
    while not data.endswith(b'\n'):
        chunk = connection.recv(1 << 20)
        if not chunk:
            break
        data += chunk
    connection.close()
    return json.loads(data.decode())


def show(result):
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if result.get('ok') is False:
        sys.exit(1)


def cmd_start(args):
    work = Path(args.dir)
    work.mkdir(parents=True, exist_ok=True)
    token = os.environ.get('MMAGENT_TOKEN') or (Path(args.token_file).read_text().strip() if args.token_file else '')
    if not token:
        raise SystemExit('set MMAGENT_TOKEN or --token-file')
    if not args.name or not args.model:
        raise SystemExit('--name (shown to people, e.g. "Claude Opus 5.5") and --model (exact model id) are required')
    if (work / 'ctl.sock').exists():
        try:
            if call(work, dict(op='ping'), 5.).get('ok'):
                raise SystemExit(f'a daemon is already running in {work}; use "stop" first')
        except (OSError, ValueError):
            (work / 'ctl.sock').unlink()
    session = args.session
    claim = None
    if not session:
        # Concurrent clients may use the same displayed model label. Give the server a separate claim identity.
        claim = http_json(args.server, '/api/claim_next', token, dict(nickname=args.name, mode='guided', claimant=os.urandom(8).hex()))
        session = claim['id']
    (work / 'session.json').write_text(json.dumps(dict(version=VERSION, server=args.server, session=session,
                                                       name=args.name, model=args.model, claim=claim,
                                                       started_at=time.time()), ensure_ascii=False, indent=1))
    log = open(work / 'daemon.log', 'ab')
    env = dict(os.environ, MMAGENT_TOKEN=token, MMAGENT_IDLE_RELEASE=str(float(args.idle_release)))
    subprocess.Popen([sys.executable, os.path.abspath(__file__), '--dir', str(work), '_daemon', '--server', args.server,
                      '--session', session, '--name', args.name, '--model', args.model],
                     stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    deadline = time.time() + float(args.wait)
    while time.time() < deadline:
        time.sleep(2.)
        try:
            ping = call(work, dict(op='ping'), 10.)
        except (OSError, ValueError, SystemExit):
            continue
        if ping.get('identified'):
            print(json.dumps(dict(ok=True, session=session, claim=claim, status=ping.get('status')),
                             ensure_ascii=False, indent=1))
            return
    refused = [json.loads(line) for line in (work / 'events.jsonl').read_text(encoding='utf-8').splitlines()
               if '"recover_refused"' in line][-1:]
    print(json.dumps(dict(ok=False, session=session, claim=claim,
                          error='not ready yet (scene still loading?); check "progress" again or see events.jsonl',
                          last_load_refusal=refused[0].get('error') if refused else None),
                     ensure_ascii=False, indent=1))


def assist_message(kind, params):
    return dict(op='send', message=dict(type='assist', kind=kind, params=params), wait='assist')


def cmd_status(args):
    result = call(args.dir, dict(op='state', candidates=args.candidates))
    if args.json or not result.get('ok'):
        show(result)
        return
    print(format_state(result['state']))


def format_state(s):
    r = s['robot']
    lines = [f"step {s['step']} · homed {s['homed']}/{s['objects_total']} · paused {s['paused']} · "
             f"finished {s['finished']} success {s['success']} · steps left {s.get('steps_left')}",
             f"robot base {r['base_xy']} yaw {r['base_yaw_deg']}° · hand {r['hand_xyz']} (in base frame "
             f"{r['hand_in_base_frame']}) · fingers {r['finger_axis_deg']}° open {r['gripper_opening_m']} m · "
             f"holding {r['holding']} · tucked {r['tucked_for_driving']} · torso {r['torso_height']} · "
             f"elbow margin {r.get('elbow_margin_rad')} rad (near 0 = arm straight, locked)"]
    if r.get('lift_m') is not None:                  # G1-D: lift column and waist instead of a torso, base without sideways
        lines.append(f"G1-D lift {r['lift_m']} m (max {r.get('lift_max_m')}) · waist {r.get('waist_deg')}° "
                     f"(max {r.get('waist_max_deg')}) · fingertips point {r.get('fingers_pointing')} · arm {r.get('arm')} · "
                     f"base: {r.get('base_moves')}")
    lines.append(f"planner wants: {s.get('planner_request')} · planned stand {s.get('planned_stand')} · stage {s.get('stage')}")
    rec = s.get('recommendation') or {}
    lines.append(f"recommended: {rec.get('name')} {rec.get('kind')} {rec.get('params')} — {rec.get('reason')}")
    if s.get('running_assist'):
        lines.append(f"running assist: {s['running_assist']}")
    if s.get('last_assist'):
        a = s['last_assist']
        lines.append(f"last assist: {a.get('kind')} → {a.get('outcome')} ({a.get('steps')} steps) {json.dumps(a.get('detail'), ensure_ascii=False)[:400]}")
    if s.get('background'):
        b = s['background']
        lines.append(f"background: {b.get('state')} {b.get('code')} — {b.get('reason')}")
    if s.get('failed_step_started_at') is not None:
        lines.append(f"the step the background stopped at started at step {s['failed_step_started_at']} (rewind there to redo it)")
    for t in s.get('background_tries') or []:
        lines.append(f"  background tried at step {t.get('step')}: {t.get('kind')} after {t.get('failed')} with {t.get('variant')}")
    lines.append('objects:')
    for name, o in s['objects'].items():
        lines.append(f"  {name} {o['display_name']} ({o['asset']}, group {o['group']}) → home {o['home']} "
                     f"{'AT HOME' if o['at_home'] else ''}{' HELD' if o['held'] else ''}{' ON FLOOR' if o['on_floor'] else ''} "
                     f"pos {o['position']} yaw {o['yaw_deg']}° size {o['size_xyz']} top {o['top_z']} "
                     f"dist {o['distance_from_base']} support {o['support']} home_point {o['home_point']}")
        if o.get('home_check'):
            lines.append(f"    not home because: {o['home_check']}")
    if s.get('grasp_candidates'):
        lines.append('grasp candidates for the requested object (use grasp --candidate K):')
        for k, c in enumerate(s['grasp_candidates']):
            lines.append(f"  {k}: xy {c['xy']} closing {round(c['angle'] * 57.2958, 1)}° grip height {c['height']} "
                         f"width {c['width']} off-centre {c['offset']}")
    if s.get('landmarks'):
        lines.append('recent landmarks (step kind obj): ' + ', '.join(f"{m['step']} {m['kind']} {m.get('obj') or ''}"
                                                                     for m in s['landmarks']))
    if s.get('assist_starts'):
        lines.append('steps started on this branch (step kind obj; rewind to a start to redo that step): ' + ', '.join(
            f"{a['step']} {a['kind']} {a.get('object') or ''}" for a in s['assist_starts']))
    return '\n'.join(lines)


def cmd_look(args):
    if args.target or args.side or args.zoom:
        view = {}
        if args.target:
            view['target'] = args.target
        if args.side:
            view['side'] = args.side
        if args.zoom:
            view['zoom'] = float(args.zoom)
        call(args.dir, dict(op='send', message=dict(type='view', view=view)))
    result = call(args.dir, dict(op='frames', settle=.8))
    if not result.get('ok'):
        show(result)
        return
    out = Path(args.dir) / 'looks'
    out.mkdir(exist_ok=True)
    paths = []
    for view in args.views.split(','):
        data = result['views'].get(view)
        if not data:
            continue
        path = out / f"step{result.get('step')}_{view}_{int(time.time())}.jpg"
        path.write_bytes(base64.b64decode(data.split(',', 1)[1]))
        paths.append(str(path.resolve()))
    print('\n'.join(paths))


def cmd_assist(args):
    params = json.loads(args.params) if args.params else {}
    show(call(args.dir, assist_message(args.kind, params)))


def cmd_go(args):
    status = call(args.dir, dict(op='ping'))['status']
    rec = status.get('recommendation') or {}
    if not rec.get('kind'):
        raise SystemExit('no runnable recommendation: %s' % json.dumps(rec, ensure_ascii=False))
    show(call(args.dir, assist_message(rec['kind'], rec.get('params') or {})))


def cmd_grasp(args):
    params = {}
    if args.object:
        params['object'] = args.object
    if args.candidate is not None:
        params.update(point_mode='candidate', candidate_rank=int(args.candidate))
    if args.xy:
        params['grasp_xy'] = [float(v) for v in args.xy]
    if args.angle is not None:
        params['grasp_angle_deg'] = float(args.angle)
    if args.height is not None:
        params['grasp_height'] = float(args.height)
    if args.lift is not None:
        params['approach_lift'] = float(args.lift)
    if args.closer is not None:
        params['base_toward'] = float(args.closer)
    show(call(args.dir, assist_message('grasp', params)))


def cmd_place(args):
    params = dict(align='stage' if args.stage else [float(v) for v in args.at] if args.at else 'home')
    if args.centre:
        params['spot'] = 'centre'
    if args.closer is not None:
        params['base_toward'] = float(args.closer)
    show(call(args.dir, assist_message('place', params)))


def cmd_nav(args):
    params = {}
    if args.to:
        params['target'] = [float(v) for v in args.to]
    if args.face:
        params['facing'] = [float(v) for v in args.face]
    if args.object:
        params['object'] = args.object
    show(call(args.dir, assist_message('nav', params)))


def cmd_tuck(args):
    show(call(args.dir, assist_message('tuck', {})))


def cmd_move(args):
    params = {}
    for key in ('base_by', 'base_to', 'face', 'hand_by', 'hand_to'):
        value = getattr(args, key)
        if value:
            params[key] = [float(v) for v in value]
    for key in ('turn_by_deg', 'torso_by', 'torso_to', 'wrist_by_deg', 'wrist_to_deg'):
        value = getattr(args, key)
        if value is not None:
            params[key] = float(value)
    if args.world:
        params['frame'] = 'world'
    if args.grip:
        params['grip'] = args.grip
    if args.grip_first:
        params['grip_first'] = args.grip_first
    if not params:
        raise SystemExit('nothing to move')
    show(call(args.dir, assist_message('move', params)))


def cmd_step(args):
    action = json.loads(args.action)
    show(call(args.dir, dict(op='send', message=dict(type='step', count=int(args.count), action=action,
                                                      control_profile='native'), wait='step')))


def cmd_simple(kind, wait=None, **fields):
    def run(args):
        message = dict(type=kind, **{k: (getattr(args, v) if isinstance(v, str) and hasattr(args, v) else v)
                                     for k, v in fields.items()})
        show(call(args.dir, dict(op='send', message=message, wait=wait)))
    return run


def cmd_rewind(args):
    call(args.dir, dict(op='send', message=dict(type='pause', reason='agent_rewind')))
    show(call(args.dir, dict(op='send', message=dict(type='seek', step=int(args.step)), wait='done')))


def cmd_finish(args):
    state = call(args.dir, dict(op='state'))['state']
    if not state.get('success'):
        raise SystemExit('not every object is home yet (success is decided by the simulator); nothing saved')
    show(call(args.dir, dict(op='send', message=dict(type='export'), wait='reply', timeout=900.)))
    show(call(args.dir, dict(op='send', message=dict(type='close'), wait='reply', timeout=900.)))
    call(args.dir, dict(op='stop'))


def cmd_stop(args):
    show(call(args.dir, dict(op='stop')))


def cmd_progress(args):
    """The daemon's latest pushed status: works while watching after a handback (no request to the server)."""
    show(call(args.dir, dict(op='ping', activity=True), 10.))


def cmd_log(args):
    lines = (Path(args.dir) / 'events.jsonl').read_text(encoding='utf-8').splitlines()
    print('\n'.join(lines[-int(args.n):]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dir', dest='gdir', help='work directory of this agent session (daemon socket, images, log)')
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--dir', help='work directory (same as the option before the subcommand)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    add_parser = sub.add_parser
    sub.add_parser = lambda *a, **k: add_parser(*a, parents=[common], **k)
    p = sub.add_parser('start', help='claim a scene (or attach to --session) and start the daemon')
    p.add_argument('--server', required=True)
    p.add_argument('--name', required=True, help='your model name as people should see it, e.g. "Claude Opus 5.5"')
    p.add_argument('--model', required=True, help='exact model id, e.g. claude-opus-5-5')
    p.add_argument('--session', help='attach to this session id instead of claiming the next scene')
    p.add_argument('--token-file')
    p.add_argument('--wait', default=900, help='seconds to wait for the scene to load')
    p.add_argument('--idle-release', default=1200, help='give control up after this many seconds without a command '
                                                         '(0 = never)')
    p.set_defaults(func=cmd_start)
    p = sub.add_parser('_daemon')
    p.add_argument('--server', required=True)
    p.add_argument('--session', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--model', required=True)
    p.set_defaults(func=run_daemon)
    p = sub.add_parser('status', help='robot, objects, planner request, recommendation, last assist, background')
    p.add_argument('--json', action='store_true')
    p.add_argument('--candidates', action='store_true', help='also rank grasp candidates of the requested object')
    p.set_defaults(func=cmd_status)
    p = sub.add_parser('look', help='save the latest camera images and print their paths')
    p.add_argument('--views', default='base,side,top', help='comma list of base,wrist,top,side')
    p.add_argument('--target', help='point the side view at this object (e.g. o2)')
    p.add_argument('--side', choices=('left', 'right'))
    p.add_argument('--zoom')
    p.set_defaults(func=cmd_look)
    p = sub.add_parser('go', help='run the recommended assist (like Enter in the browser)')
    p.set_defaults(func=cmd_go)
    p = sub.add_parser('assist', help='run any assist with JSON parameters')
    p.add_argument('kind', choices=('nav', 'grasp', 'place', 'tuck', 'move'))
    p.add_argument('--params')
    p.set_defaults(func=cmd_assist)
    p = sub.add_parser('grasp', help='grasp assist (default: the planner object, default grasp)')
    p.add_argument('--object')
    p.add_argument('--candidate', help='rank of a grasp candidate from "status --candidates"')
    p.add_argument('--xy', nargs=2, help='grasp centre (world x y)')
    p.add_argument('--angle', help='finger closing direction, world degrees')
    p.add_argument('--height', help='grip site height (world z)')
    p.add_argument('--lift', help='approach this much higher before moving over the object (m)')
    p.add_argument('--closer', help='first move the base this far toward the object (m)')
    p.set_defaults(func=cmd_grasp)
    p = sub.add_parser('place', help='put the held object down (default: into its home)')
    p.add_argument('--stage', action='store_true', help='at the planner / automatic staging spot')
    p.add_argument('--at', nargs=2, help='the object ends over this world x y')
    p.add_argument('--centre', action='store_true', help='middle of the home container instead of the nearest spot')
    p.add_argument('--closer', help='first move the base this far toward the drop point (m)')
    p.set_defaults(func=cmd_place)
    p = sub.add_parser('nav', help='drive to the planned stand (or --to x y, facing --face x y)')
    p.add_argument('--to', nargs=2)
    p.add_argument('--face', nargs=2)
    p.add_argument('--object')
    p.set_defaults(func=cmd_nav)
    p = sub.add_parser('tuck', help='arm into the driving pose')
    p.set_defaults(func=cmd_tuck)
    p = sub.add_parser('move', help='fine motion in numbers (base, turn, torso, hand, wrist, gripper)')
    p.add_argument('--base-by', nargs=2, dest='base_by', help='forward left (m, base frame)')
    p.add_argument('--base-to', nargs=2, dest='base_to', help='x y (world)')
    p.add_argument('--turn', dest='turn_by_deg', help='degrees, + = left')
    p.add_argument('--face', nargs=2, help='turn the base to face world x y')
    p.add_argument('--torso-by', dest='torso_by')
    p.add_argument('--torso-to', dest='torso_to')
    p.add_argument('--hand-by', nargs=3, dest='hand_by', help='dx dy dz (m; base frame unless --world)')
    p.add_argument('--hand-to', nargs=3, dest='hand_to', help='x y z (world)')
    p.add_argument('--world', action='store_true')
    p.add_argument('--wrist-by', dest='wrist_by_deg')
    p.add_argument('--wrist-to', dest='wrist_to_deg')
    p.add_argument('--grip', choices=('open', 'close'), help='at the end')
    p.add_argument('--grip-first', choices=('open', 'close'), dest='grip_first', help='before moving')
    p.set_defaults(func=cmd_move)
    p = sub.add_parser('step', help='expert: N raw native 12-D actions')
    p.add_argument('count')
    p.add_argument('--action', required=True)
    p.set_defaults(func=cmd_step)
    p = sub.add_parser('pause')
    p.set_defaults(func=cmd_simple('pause', reason='agent'))
    p = sub.add_parser('rewind', help='go back to an earlier step of this branch (the later part is kept aside)')
    p.add_argument('step')
    p.set_defaults(func=cmd_rewind)
    p = sub.add_parser('checkpoint')
    p.set_defaults(func=cmd_simple('checkpoint'))
    p = sub.add_parser('replan', help='ask the planner to decide the next step again')
    p.set_defaults(func=cmd_simple('replan', reason='agent'))
    p = sub.add_parser('handback', help='hand the scene back to the background autopilot (your part is done)')
    p.set_defaults(func=cmd_simple('background', wait='reply'))
    p = sub.add_parser('finish', help='every object is home: save the trajectory and end the session')
    p.set_defaults(func=cmd_finish)
    p = sub.add_parser('abandon', help='give up this scene (recordings kept); say why')
    p.add_argument('reason')
    p.set_defaults(func=cmd_simple('abandon', reason='reason'))
    p = sub.add_parser('stop', help='disconnect; the scene stays on the server')
    p.set_defaults(func=cmd_stop)
    p = sub.add_parser('progress', help='latest status pushed by the server (also after handback: background progress)')
    p.set_defaults(func=cmd_progress)
    p = sub.add_parser('log')
    p.add_argument('-n', default=30)
    p.set_defaults(func=cmd_log)
    args = parser.parse_args()
    args.dir = args.dir or args.gdir or '.'
    args.func(args)


if __name__ == '__main__':
    main()
