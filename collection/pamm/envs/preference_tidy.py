"""RoboCasa kitchen task that assigns objects and destinations to work surfaces by zone."""
from robocasa.environments.kitchen.kitchen import *
try:
    import pamm.lw_containers as LWC
    LWC.register()
except Exception:
    pass

# Map semantic groups to Lightwheel object categories.
GROUP_TO_OBJGROUP = {
    "drink": "juice", "drinkware": "glass_cup", "vegetable": "lettuce",
    "fruit": "lemon_wedge", "condiment": "mustard", "utensil": "whisk",
    "canned_food": "flour_bag", "spice": "cinnamon", "cleaner": "spray",
    "bread_food": "hotdog_bun", "food": "chicken_drumstick",
}
# Map semantic homes to fixture references.
HOME_TO_FIXTURE = {
    "sink": "sink", "basket": "sink",
    "drawer": "drawer",
    "fridge": "fridge",
    "cabinet": "cab", "cab": "cab",
}

_DEFAULT_SPEC = {
    "objects": [
        dict(name="o0", group="drink", home="sink", fragile=False, zone=0),
        dict(name="o1", group="drinkware", home="cab", fragile=True, zone=0),
        dict(name="o2", group="drink", home="sink", fragile=False, zone=1),
        dict(name="o3", group="drinkware", home="cab", fragile=True, zone=1),
    ],
    "conflict_cell": "FxC",
    "active_primitives": ["F", "C"],
}


def _readable_surface(fx_name):
    """robocasa fixture name → 人类可读表面名(供 instruction)。"""
    n = fx_name.lower()
    if n.startswith("island"):
        return "island"
    if n.startswith("dining"):
        return "dining table"
    if "counter" in n:
        return "counter"
    return "counter"


class SceneCapacityError(Exception):
    def __init__(self, detail):
        self.detail = detail
        super().__init__(str(detail))


class SceneInitializationExhausted(RuntimeError):
    def __init__(self, attempts, rejections):
        self.detail = dict(reason='bounded_scene_initialization_exhausted',
                           attempts=attempts, capacity_rejections=list(rejections))
        super().__init__('Scene initialization exhausted its existing 49 model attempts')


class PreferenceTidy(Kitchen):
    EPISODE_SPEC = _DEFAULT_SPEC

    @classmethod
    def set_episode_spec(cls, spec):
        from copy import deepcopy
        cls.EPISODE_SPEC = deepcopy(spec)
        cls._ZA_TRIES = {}

    def __init__(self, *args, **kwargs):
        self._spec = dict(type(self).EPISODE_SPEC)
        self.capacity_rejections = []
        super().__init__(*args, **kwargs)

    def _load_model(self, attempt_num=1):
        self.model_attempt = attempt_num
        if attempt_num >= 50:
            raise SceneInitializationExhausted(attempt_num-1,self.capacity_rejections)
        if self._spec.get("scene_seeds"):
            self.rng = np.random.default_rng(self._spec["scene_seeds"]["env_seed"])
        try:
            result = super()._load_model(attempt_num=attempt_num)
            from pamm.grasp_constraint import add_slots
            add_slots(self.model, self.objects)
            return result
        except SceneCapacityError as exc:
            # Use the native model retry sequence and its 50-attempt bound.
            # This happens before physics or recording, while the layout and
            # variants can still be resampled together reproducibly.
            self.capacity_rejections.append(dict(attempt=attempt_num, **exc.detail))
            print("  [scene-capacity] resample", exc.detail, flush=True)
            self._destroy_sim()
            return self._load_model(attempt_num=attempt_num+1)

    def _create_objects(self):
        if self._spec.get("scene_seeds"):
            self.rng = np.random.default_rng(np.random.SeedSequence([
                self._spec["scene_seeds"]["object_seed"], self.model_attempt]))
        super()._create_objects()
        if "object_cfgs" in self._ep_meta or self._spec.get('_replay_drawer'):
            return
        self._assign_source_surfaces()

    def _assign_source_surfaces(self):
        """Select source surfaces for the resolved object variants."""
        from pamm.placement_geometry import fixture_bounds
        from pamm.source_surface_assignment import assign_sources, pack_surface, _world_box, forbidden_sources
        cfgs = {c["name"]: c for c in self.object_cfgs}
        specs = self._spec['objects']
        nz = len(self._zone_surfaces)
        surfaces = []
        for name, fixture, *_ in self._surfaces:
            if 'corner' in name.lower():
                continue
            regions = fixture.get_reset_regions(env=self)
            area = sum(float(np.prod(np.asarray(r['size'])[:2])) for r in regions.values())
            surfaces.append(dict(name=name, fixture=fixture, regions=regions, area=area))
        boxes = {name: fixture_bounds(fixture) for name, fixture in self.fixtures.items()}
        homes = {}
        for spec in specs:
            home = spec['home']
            if home in homes:
                continue
            mapped = self._zone_surfaces[int(spec.get('home_zone', 0)) % nz][0]
            homes[home] = {mapped}
            fx = self._home_fixture(home)
            if fx is not None:
                for surface in surfaces:
                    if OU.point_in_fixture([*np.asarray(fx.pos)[:2], 1.0],
                                           surface['fixture'], only_2d=True):
                        homes[home].add(surface['name'])
        blocks = []
        for zone in sorted({int(s.get('zone', 0)) % nz for s in specs}):
            group = [s for s in specs if int(s.get('zone', 0)) % nz == zone]
            forbidden = forbidden_sources(group, homes, [s[0] for s in self._zone_surfaces])
            blocks.append(dict(zone=zone, original=self._zone_surfaces[zone][0],
                forbidden=forbidden, items=[dict(name=s['name'],
                    size=np.asarray(self.objects[s['name']].size, float),
                    horizontal_radius=float(np.linalg.norm(np.asarray(
                        self.objects[s['name']].get_bbox_points())[:, :2], axis=1).max())) for s in group]))

        def can_pack(surface, block):
            occupied = []
            # Reserve the complete movable container sampling envelope. Its
            # physical home remains where the initial home selection put it.
            for cfg in self.object_cfgs:
                if cfg['name'].startswith('c_') and cfg['placement']['fixture'] is surface['fixture']:
                    region = cfg['reset_region']
                    occupied.append(_world_box(surface['fixture'], np.asarray(region['offset']),
                                               max(region['size']) / 2))
            return pack_surface(surface['fixture'], surface['regions'], block['items'],
                obstacles=[box for name, box in boxes.items() if name != surface['name']],
                occupied=occupied)

        assignment, report = assign_sources(blocks, surfaces, can_pack)
        from pamm.asset_variants import actual_variants
        report['variants'] = actual_variants(self)
        report['home_surfaces'] = {home: sorted(names) for home, names in homes.items()}
        report['original_zone_surfaces'] = [surface[0] for surface in self._zone_surfaces]
        self.source_surface_assignment = report
        if assignment is None:
            # The capacity result applies to this assignment of sampled assets.
            raise SceneCapacityError(report)
        chosen = {surface['name']: surface for surface in surfaces}
        changes = []
        home_zones = {int(s.get('home_zone', 0)) % nz for s in specs}
        for block in blocks:
            zone = block['zone']
            result = assignment[zone]
            surface = chosen[result['fixture']]
            if zone not in home_zones:
                self._zone_surfaces[zone] = next(s for s in self._surfaces if s[0] == surface['name'])
            for item in block['items']:
                name = item['name']
                option = result['packing'][name]
                cfg = cfgs[name]
                cfg['placement'].update(fixture=surface['fixture'], size=None,
                                        pos=(0.0, 0.0), margin=.04)
                # RoboCasa subtracts .04 from the reset region. The remaining
                # inner square is exactly the packed envelope, including all
                # sampled yaws; its own full support was already checked.
                cfg['reset_region'] = dict(size=[option['width']+.04]*2,
                                           offset=option['centre'])
                changes.append(dict(object=name, zone=zone, original=block['original'],
                    fixture=surface['name'], source_region=option['source_region'],
                    bootstrap_envelope=option['box'].tolist()))
        report['assignments'] = changes
        self.init_robot_base_ref = cfgs[specs[0]['name']]['placement']['fixture']
        print('  [source-surface-assignment]', report, flush=True)

    def _setup_kitchen_references(self):
        super()._setup_kitchen_references()
        self.sink = self.register_fixture_ref("sink", dict(id=FixtureType.SINK))
        self.cab = self.register_fixture_ref(
            "cab", dict(id=FixtureType.CABINET, ref=self.sink))
        from pamm.drawer_pick import select_top_drawer
        recorded = self._spec.get('_replay_drawer')
        if recorded:
            self.drawer = self.fixtures[recorded]
            self.drawer_selection = dict(policy='recorded_replay_only', selected=self.drawer.name)
        else:
            self.drawer, self.drawer_selection = select_top_drawer(self.fixtures,
                excluded=self._spec.get('_drawer_exclusions', ()))
        print('  [drawer-pick]', self.drawer_selection, flush=True)
        if self.drawer is None:
            exclusions = list(self._spec.get('_drawer_exclusions', ()))
            candidates = self.drawer_selection.get('candidates', [])
            if (not exclusions and self.drawer_selection.get('policy') == 'interior_area_width_name/1'
                    and all(row.get('reason') == 'front_clearance_unavailable' for row in candidates)):
                from pamm.generation_rejections import RoomEligibilityError, room_geometry_identity
                raise RoomEligibilityError('no_eligible_top_drawer', room_geometry_identity(self.fixtures),
                    evidence=dict(drawer_selection=self.drawer_selection, excluded_drawers=[],
                                  layout_id=getattr(self, 'layout_id', None),
                                  style_id=getattr(self, 'style_id', None)))
            raise ValueError('No eligible top drawer')
        try:
            self.fridge = self.register_fixture_ref("fridge", dict(id=FixtureType.FRIDGE))
        except Exception:
            self.fridge = self.cab
        all_surfs, open_surfs = [], []
        for name, fx in self.fixtures.items():
            t = type(fx).__name__
            if any(k in t.lower() for k in ("counter", "island")) or name.startswith("dining"):
                try:
                    p = fx.pos
                    rec = (name, fx, (round(float(p[0]), 2), round(float(p[1]), 2)))
                except Exception:
                    continue
                all_surfs.append(rec)
                if "corner" not in name.lower():
                    open_surfs.append(rec)
        # Include destination zones when counting the work surfaces required by the scene.
        _zs = ([o.get("zone", 0) for o in self._spec["objects"]]
               + [o.get("home_zone", 0) for o in self._spec["objects"]])
        zones_needed = (max(_zs) if _zs else 0) + 1
        # Prefer open work surfaces for pickup and placement.
        surfs = list(open_surfs)
        if not surfs:
            surfs = all_surfs
        # 按 (x,y) 排序,保证 zone 顺序稳定
        surfs.sort(key=lambda s: (s[2][0], s[2][1]))
        self._surfaces = surfs                       # [(name, fx, pos)] 优先开阔面, 不足补corner
        # 从可用表面里挑 zones_needed 个"空间上最分散"的
        self._zone_surfaces = self._pick_spread_surfaces(zones_needed)
        self._align_zone_surfaces()
        # A shallow tray needs a broad work surface. Prefer an island, keeping
        # the abstract home-zone index and swapping whole zone assignments
        # before any object placement configs are created.
        tray_home = next((o for o in self._spec["objects"] if o["home"] == "tray"), None)
        if tray_home is not None:
            from pamm.placement_geometry import fixture_bounds, tray_sampling_regions
            all_bounds = {name: fixture_bounds(fx) for name, fx in self.fixtures.items()}
            self.tray_admission = []
            choices = {}
            for name, fixture, *_ in self._surfaces:
                surface = fixture_bounds(fixture)
                regions = fixture.get_reset_regions(env=self)
                options = tray_sampling_regions(fixture, regions,
                          [box for other, box in all_bounds.items() if other != name],
                          size=self.MOVABLE_SAMPLE_SIZE)
                choices[name] = options
                self.tray_admission.append(dict(surface=name, bounds=surface.tolist(),
                                               candidate_regions=len(options)))
            candidates = [s for s in self._surfaces if choices[s[0]]]
            if not candidates:
                import json
                raise ValueError("tray_home_no_surface_with_overhead_clearance: " + json.dumps(self.tray_admission))
            def area(surface):
                p = np.asarray(surface[1].get_ext_sites(all_points=True, relative=False))
                return float(np.prod(p[:, :2].max(0) - p[:, :2].min(0)))
            chosen = max(candidates, key=lambda s: ("island" in s[0].lower(), area(s)))
            self._tray_reset_region = choices[chosen[0]][0]
            hz = int(tray_home.get("home_zone", 0)) % len(self._zone_surfaces)
            source = next((i for i, s in enumerate(self._zone_surfaces) if s[0] == chosen[0]), None)
            if source is not None:
                self._zone_surfaces[source], self._zone_surfaces[hz] = self._zone_surfaces[hz], chosen
            else:
                self._zone_surfaces[hz] = chosen
        self.init_robot_base_ref = self._zone_surfaces[0][1]

    def _align_zone_surfaces(self):
        """Align zone indices with the work surfaces that hold their destinations."""
        _cls = PreferenceTidy
        if not hasattr(_cls, "_ZA_TRIES"):
            _cls._ZA_TRIES = {}
        # Key retries by scene identity across kitchen resampling.
        _za_key = (str(self._spec.get("conflict_cell", "")),
                   tuple((o.get("name", ""), o.get("home", ""))
                         for o in self._spec.get("objects", [])))
        _cls._ZA_TRIES[_za_key] = _cls._ZA_TRIES.get(_za_key, 0) + 1
        _za_n = _cls._ZA_TRIES[_za_key]
        if _za_n > 1:
            print("  [zone-align] 同场景第%d 次尝试(上次建模失败)" % _za_n, flush=True)
        zs = list(self._zone_surfaces)
        nz = len(zs)
        if nz < 2:
            return
        # home → 目标分区号(取 spec 权威值), 抽屉优先
        want = {}
        for o in self._spec.get("objects", []):
            hn = o.get("home")
            if not hn or hn in want:
                continue
            want[hn] = int(o.get("home_zone", 0)) % nz
        order = ["drawer"] + [h for h in sorted(want) if h != "drawer"]
        placed, used, moved = {}, set(), []
        for hn in order:
            if hn not in want:
                continue
            fx = self._home_fixture(hn)
            if fx is None:
                continue
            try:
                p = [float(fx.pos[0]), float(fx.pos[1]), 1.0]
            except Exception:
                continue
            src = None
            for i, s in enumerate(zs):
                if i in used:
                    continue
                try:
                    if OU.point_in_fixture(point=p, fixture=s[1], only_2d=True):
                        src = i
                        break
                except Exception:
                    continue
            if src is None:
                continue
            tgt = want[hn]
            if tgt in placed:
                continue                      # 该目标位已被更高优先的 home 占掉
            placed[tgt] = zs[src]
            used.add(src)
            moved.append("%s: 第%d块 → 第%d块(%s)" % (hn, src, tgt, zs[src][0][-22:]))
        if not placed:
            return
        rest = [s for i, s in enumerate(zs) if i not in used]
        out = []
        for i in range(nz):
            if i in placed:
                out.append(placed[i])
            else:
                out.append(rest.pop(0) if rest else zs[i])
        self._zone_surfaces = out
        print("  [zone-align] %s | 新顺序 %s"
              % ("; ".join(moved), [s[0][-22:] for s in out]), flush=True)

    def _pick_spread_surfaces(self, k):
        """从所有表面里挑 k 个空间上最分散的(贪心最远点),喂 G 势的散布。"""
        surfs = self._surfaces
        if len(surfs) <= k:
            return surfs if surfs else [(self.counter_ref(), None, (0, 0))]
        chosen = [surfs[0]]
        while len(chosen) < k:
            best, bestd = None, -1
            for s in surfs:
                if s in chosen:
                    continue
                d = min((s[2][0] - c[2][0]) ** 2 + (s[2][1] - c[2][1]) ** 2 for c in chosen)
                if d > bestd:
                    bestd, best = d, s
            chosen.append(best)
        return chosen

    def _home_fixture(self, home_name):
        if home_name in self.MOVABLE_HOMES:
            return None
        ref = HOME_TO_FIXTURE.get(home_name, "sink")
        return {"sink": self.sink, "drawer": self.drawer,
                "fridge": self.fridge, "cab": self.cab}.get(ref, self.sink)

    def get_ep_meta(self):
        ep_meta = super().get_ep_meta()
        # 动态指令:列出实际用到的表面(去重),仍 goal-level(只圈范围,不分解/不含偏好)
        used = []
        surface_names = [surface[0] for surface in self._zone_surfaces]
        if hasattr(self, 'source_surface_assignment'):
            object_names = {o['name'] for o in self._spec['objects']}
            surface_names = list(dict.fromkeys(
                cfg['placement']['fixture'] if isinstance(cfg['placement']['fixture'], str)
                else cfg['placement']['fixture'].name
                for cfg in self.object_cfgs if cfg['name'] in object_names))
        for surface_name in surface_names:
            rn = _readable_surface(surface_name)
            if rn not in used:
                used.append(rn)
        if len(used) == 1:
            lang = f"tidy the {used[0]}"
        else:
            lang = "tidy the " + " and the ".join(used)
        ep_meta["lang"] = lang
        objs = self._spec["objects"]
        ep_meta["preference_meta"] = {
            "objects": [dict(name=o["name"], group=o["group"], home_type=o["home"],
                             fragile=o.get("fragile", False), hazard=o.get("hazard", False),
                             zone=o.get("zone", 0))
                        for o in objs],
            "conflict_cell": self._spec.get("conflict_cell"),
            "active_primitives": self._spec.get("active_primitives", ["F", "C"]),
            "n_objs": len(objs),
            "surfaces_used": surface_names,
            "home_zone_surfaces": [s[0] for s in self._zone_surfaces],
            "source_surface_assignment": getattr(self, 'source_surface_assignment', None),
            "terminal_spec": {"goal_checks": [
                dict(obj=o["name"], predicate="inside_of", target=o["home"]) for o in objs]},
        }
        return ep_meta

    MOVABLE_HOMES = ("tray",)
    MOVABLE_SAMPLE_SIZE = 0.50

    def sample_object(self, groups, *args, **kwargs):
        from pamm.asset_variants import sample_allowed
        return sample_allowed(super().sample_object, groups, *args, **kwargs)

    def _get_obj_cfgs(self):
        from pamm.asset_variants import select_variant
        cfgs = []
        objs = self._spec["objects"]
        n_zone_surf = len(self._zone_surfaces)
        for i, o in enumerate(objs):
            zone = o.get("zone", 0) % n_zone_surf
            surf_fx = self._zone_surfaces[zone][1]
            cfgs.append(dict(
                name=o["name"],
                obj_groups=select_variant(o.get("asset") or GROUP_TO_OBJGROUP.get(o["group"], "juice"),
                                          o.get("asset_variant")),
                init_robot_here=(i == 0),
                placement=dict(fixture=surf_fx, size=None,
                               pos=(0.0, 0.0)) if surf_fx is not None else
                          dict(fixture=self.sink, size=(0.3, 0.3), pos=(0, 0)),
            ))
        # Movable containers are named c_<home> on their destination surfaces.
        for hn in sorted({o["home"] for o in objs if o["home"] in self.MOVABLE_HOMES}):
            hz = next((o.get("home_zone", 0) for o in objs if o["home"] == hn), 0) % n_zone_surf
            surf_fx = self._zone_surfaces[hz % max(len(self._zone_surfaces), 1)][1]
            s = self.MOVABLE_SAMPLE_SIZE
            cfgs.append(dict(
                name="c_%s" % hn,
                reset_region={k: v for k, v in self._tray_reset_region.items() if k != "source_region"},
                obj_groups=select_variant(hn, os.environ.get("PAMM_TRAY_VARIANT",
                    "lightwheel/tray/Tray011/model.xml") if hn == "tray" else None),
                placement=dict(fixture=surf_fx, size=(s, s), pos=(0.0, 0.0), rotation=0.0)
                          if surf_fx is not None else
                          dict(fixture=self.sink, size=(s, s), pos=(0, 0), rotation=0.0),
            ))
        return cfgs

    def _check_success(self):
        from pamm.home_status import evaluate_home
        objs = [o for o in self._spec["objects"] if not o.get("is_distractor")]
        return bool(objs) and all(bool(evaluate_home(self, o["name"],
            None if o["home"] in self.MOVABLE_HOMES else self._home_fixture(o["home"]), o["home"]))
            for o in objs)
