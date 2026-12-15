"""Independent three gates; unknown quality is not implicitly clean."""


def tiers(metadata):
    from .human_disposition import excluded
    if excluded(metadata):
        return dict(raw=False, main=False, strict=False, partial_aux=False,
                    base_bc=False, specialist_label=None, abandoned=True)
    from .preference_labels import canonical_record
    metadata = canonical_record(metadata)
    full = metadata.get("success") is True
    normal = metadata.get("normal_behavior") is True and not metadata.get('behavior_evidence', {}).get('rejected')
    labelled = metadata.get("posterior") in ("F", "C", "G", "S") and metadata.get("ambiguous") is False
    main = full and normal and labelled
    return dict(raw=True, main=main, strict=main and metadata.get("no_hazard") is True,
                partial_aux=not full, base_bc=normal,
                specialist_label=metadata.get("posterior") if main else None)


def usable_intervals(frame_count, reviewed):
    """Return explicitly labeled contiguous intervals."""
    result, end = [], 0
    for row in sorted(reviewed, key=lambda r: r["start"]):
        start, stop = row["start"], row["stop"]
        if not 0 <= start < stop <= frame_count or start < end:
            raise ValueError("Invalid or overlapping reviewed frame intervals")
        if not row.get("reviewer") or row.get("usable") is not True:
            raise ValueError("Usability requires explicit reviewer evidence")
        result.append(dict(row))
        end = stop
    return result
