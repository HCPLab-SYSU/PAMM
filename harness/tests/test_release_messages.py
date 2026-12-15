"""Exercise the planner SDK boundary, policy call and review HTTP request."""
import json
from types import SimpleNamespace
import pytest

from pamm_harness.planner import pamm_runner as runner
from pamm_harness.planner.pamm_config import PREFERENCES, TOOLS
from pamm_harness.planner.tools.pamm_tools import Harness
from pamm_harness.settings import load
from test_pamm import FakePolicy
from test_pamm_action_review import ReviewEnv, http_review


@pytest.mark.parametrize('target', list('FCGS') + ['override'])
@pytest.mark.parametrize('rotation', [None, 0.5])
def test_outgoing_messages(target, rotation, tmp_path, monkeypatch, http_review):
    import openai_codex
    cfg = load('configs/experiments/pamm.yaml').run_config()
    task = 'Tidy the worktop.' if target == 'override' else 'Tidy the kitchen.'
    pref = PREFERENCES.get(target, 'Store fragile items safely.')
    cfg.action_review = {**http_review.config, 'max_rotation_delta': rotation}
    sent = {}

    class CapturedTurn(Exception):
        pass

    class Client:
        id = 'offline-capture'
        def __init__(self, startup):
            self._client = self
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def request(self, *args, **kwargs):
            return SimpleNamespace(data=[SimpleNamespace(name='env', tools=TOOLS)])
        async def thread_start(self, **options):
            sent['briefing'] = options['base_instructions']
            return self
        async def turn(self, prompt, **kwargs):
            sent['first'] = prompt
            raise CapturedTurn()

    monkeypatch.setattr(openai_codex, 'AsyncCodex', Client)
    with pytest.raises(CapturedTurn):
        runner._run_harness_in_process(cfg, ReviewEnv(), task, pref, tmp_path)
    assert task in sent['briefing'] and pref in sent['briefing']
    assert 'Observe' in sent['first']

    policy = FakePolicy()
    harness = Harness(ReviewEnv(), policy, tmp_path, task, review_config=cfg.action_review, preference=pref)
    harness.execute('Place the cup on the shelf.', max_chunks=1)
    assert policy.prompts == [task + ' Current action: Place the cup on the shelf.']
    messages = http_review.requests[0]['body']['messages']
    prompt = messages[0]['content']
    context = json.loads(messages[1]['content'][0]['text'])
    assert context['task'] == task and context['preference'] == pref
    assert '12-dimensional' in prompt and 'max_delta' in prompt
    assert ('max_rotation_delta' in prompt) == (rotation is not None)
    assert all(ord(c) < 128 for c in sent['briefing'] + sent['first'] + policy.prompts[0] + prompt)

