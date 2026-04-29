from nerv.training import BaseParams


class SlotFormerParams(BaseParams):
    project = 'SlotFormer'

    # training settings
    gpus = 2
    max_epochs = 20
    save_interval = 0.25
    eval_interval = 2
    save_epoch_end = True
    n_samples = 5
    print_iter = 100
    eval_step_interval = 2000
    eval_max_batches = 50

    # optimizer settings
    optimizer = 'Adam'
    lr = 2e-4
    warmup_steps_pct = 0.05

    # data settings
    dataset = 'clevrer_slots'
    data_root = '../../../data/raw_clevrer'
    slots_root = '../../../data/raw_clevrer/clevrer_slots.pkl'
    train_split = 'train'
    val_split = 'train'
    # Local CLEVRER has only train videos; reserve the last 1000 videos for
    # held-out validation so val metrics are not computed on training videos.
    train_video_id_range = (0, 9000)
    val_video_id_range = (9000, 10000)
    n_sample_frames = 6 + 10
    frame_offset = 2
    load_img = True
    load_attrs = True
    load_rules = True
    rule_dim = 64
    filter_enter = True
    train_batch_size = 32
    val_batch_size = 64
    num_workers = 8

    # model configs
    model = 'SemanticSlotFormer'
    resolution = (64, 64)
    input_frames = 6

    num_slots = 7
    slot_size = 128
    slot_dict = dict(
        num_slots=num_slots,
        slot_size=slot_size,
    )

    rollout_dict = dict(
        num_slots=num_slots,
        slot_size=slot_size,
        history_len=input_frames,
        t_pe='sin',
        slots_pe='',
        d_model=slot_size * 2,
        num_layers=4,
        num_heads=8,
        ffn_dim=slot_size * 2 * 4,
        norm_first=True,
    )

    # same frozen decoder as official CLEVRER SlotFormer
    dec_dict = dict(
        dec_channels=(128, 64, 64, 64, 64),
        dec_resolution=(8, 8),
        dec_ks=5,
        dec_norm='',
        dec_ckp_path='../pretrained/stosavi_clevrer_params/model_12.pth',
    )

    semantic_dict = dict(
        use_attr=True,
        num_colors=8,
        num_materials=2,
        num_shapes=3,
        rule_dim=rule_dim,
        rule_adapter_dim=64,
        attr_probe_loss_w=0.1,
        rule_names=[
            'elastic_collision',
            'boundary_reflection',
            'material_controls_restitution',
            'has_metal',
            'has_rubber',
            'mixed_material_scene',
            'has_collision_video',
            'has_collision_clip',
            'num_objects_norm',
            'moving_objects_frac',
            'visible_objects_frac',
            'has_sphere',
            'has_cube',
            'has_cylinder',
        ],
    )

    loss_dict = dict(
        rollout_len=n_sample_frames - rollout_dict['history_len'],
        use_img_recon_loss=True,
    )

    slot_recon_loss_w = 1.
    img_recon_loss_w = 1.
    attr_probe_loss_w = semantic_dict['attr_probe_loss_w']
