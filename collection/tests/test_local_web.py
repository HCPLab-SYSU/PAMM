"""A local-only HTTP check without creating any simulator worker or live session."""
import asyncio
import secrets
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from collection.scripts.teleop_server import load_requests, make_app


def test_operator_can_open_ui_and_list_one_request(tmp_path):
    root = Path(__file__).resolve().parents[1]
    token = secrets.token_urlsafe(32)
    requests = load_requests(root/'examples/kitchen-four.json')

    async def run():
        app = make_app(requests=requests, token=token, output=tmp_path/'sessions', max_warm=0,
                       max_background=0, preheat_enabled=False)
        async with TestClient(TestServer(app, host='127.0.0.1')) as client:
            page = await client.get('/')
            assert page.status == 200 and '<html' in (await page.text()).lower()
            assert (await client.get('/api/requests')).status == 401
            listed = await client.get('/api/requests', headers={'Authorization': 'Bearer ' + token})
            assert listed.status == 200
            assert {r['id'] for r in await listed.json()} == set(requests)
            assert not app['sessions']
    asyncio.run(run())
