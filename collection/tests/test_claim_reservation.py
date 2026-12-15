"""Exercise the claim behavior shipped in the combined service/client using only in-memory session rows."""
import time
from types import SimpleNamespace

from collection.scripts.teleop_server import claim_candidates


def test_loading_hold_preserved_and_owned_by_client_not_its_model_label():
    sid='test-session'
    handle=SimpleNamespace(id=sid, background_state=None, closing=False, suspending=False,
                           process=SimpleNamespace(is_alive=lambda: True), status={'initializing':True},
                           preload_row=None)
    app={'sessions':{sid:handle}, 'claim_holds':{sid:time.monotonic()-1},'claim_holders':{sid:'client-a'},
         'suspended':{}, 'requests':{}}
    # The claimant has not attached yet. Another CLI copy should not take ownership when a slow load crosses the TTL.
    claim_candidates(app,'manual','client-b')
    assert app['claim_holds'][sid] > time.monotonic() and app['claim_holders'][sid]=='client-a'
