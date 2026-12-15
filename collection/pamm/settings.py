"""Environment variables for scene generation, collection, rendering and replay."""

SETTINGS = {
    'PAMM_ROBOT': 'PandaOmron (default) or G1DDex1; see pamm/robots/profile.py',
    'PAMM_ROOT': 'collection repository root (default: parent of pamm)',
    'PAMM_G1D_ASSET_DIR': 'G1-D model built by pamm/robots/g1d_build.py (default: assets/g1d_dex1_v5)',
    'PAMM_RENDER_PYTHON': 'robocasa-environment python used by scripts/export_lerobot.py to render images',
    'PAMM_RUN_SIM_TESTS': 'set to 1 to run the tests that build simulated scenes',
    'PAMM_GRASP_ASSIST': '0 for native control, 1 for scripted grasp assistance',
    'PAMM_GRASP_ATTACHMENT': 'position in interactive collection (weld: scripted collection)',
    'PAMM_COLLISION_NAV': '1: collision-aware navigation grid',
    'PAMM_PASSIVE_SUPPORT_POLICY': 'bounded_support: how objects resting on furniture are settled',
    'PAMM_NAV_LINE_TRACKING': '1: drives track the planned line',
    'PAMM_ASSET_POLICY': 'unfiltered: accept the archived (possibly quarantined) object assets',
    'PAMM_TRAY_VARIANT': 'tray asset variant of the archived scene',
}
