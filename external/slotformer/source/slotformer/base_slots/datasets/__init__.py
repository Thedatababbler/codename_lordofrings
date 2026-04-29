from .clevrer import build_clevrer_dataset, build_clevrer_slots_dataset


def build_dataset(params, val_only=False):
    dst = params.dataset
    if dst.startswith('clevrer'):
        builders = {
            'clevrer': build_clevrer_dataset,
            'clevrer_slots': build_clevrer_slots_dataset,
        }
        return builders[dst](params, val_only=val_only)
    if dst.startswith('obj3d'):
        from .obj3d import build_obj3d_dataset, build_obj3d_slots_dataset
        builders = {
            'obj3d': build_obj3d_dataset,
            'obj3d_slots': build_obj3d_slots_dataset,
        }
        return builders[dst](params, val_only=val_only)
    if dst.startswith('phyre'):
        from .phyre import build_phyre_dataset, build_phyre_slots_dataset, \
            build_phyre_rollout_slots_dataset
        builders = {
            'phyre': build_phyre_dataset,
            'phyre_slots': build_phyre_slots_dataset,
            'phyre_rollout_slots': build_phyre_rollout_slots_dataset,
        }
        return builders[dst](params, val_only=val_only)
    if 'physion' in dst:
        from .physion import build_physion_dataset, build_physion_slots_dataset, \
            build_physion_slots_label_dataset
        builders = {
            'physion': build_physion_dataset,
            'physion_slots': build_physion_slots_dataset,
            'physion_slots_label': build_physion_slots_label_dataset,
        }
        return builders[dst[:dst.rindex('_')]](params, val_only=val_only)
    raise NotImplementedError(f'{dst} dataset is not implemented.')
