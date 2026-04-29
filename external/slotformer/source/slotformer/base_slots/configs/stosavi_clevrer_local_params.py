from slotformer.base_slots.configs.stosavi_clevrer_params import SlotFormerParams as _Base


class SlotFormerParams(_Base):
    # Local project layout used in llm-rule-world-model.
    data_root = '../../../data/raw_clevrer'
    train_split = 'train'
    val_split = 'train'
    extract_test = False
    train_batch_size = 8
    val_batch_size = 8
    num_workers = 4
