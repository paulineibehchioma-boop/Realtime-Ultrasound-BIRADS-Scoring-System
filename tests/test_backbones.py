from birads.backbones import ALL_BACKBONES, ALL_EXCEPT_VGG16, GROUPS, MEDICAL_BACKBONES


def test_groups_cover_every_backbone_except_vgg16_exactly_once():
    in_groups = [b for g in GROUPS.values() for b in g]
    assert len(in_groups) == len(set(in_groups)), "a backbone is in two groups"
    assert sorted(in_groups) == sorted(ALL_EXCEPT_VGG16)
    assert "vgg16" not in in_groups


def test_groups_are_small_enough_for_one_gpu_session():
    assert all(len(g) <= 5 for g in GROUPS.values())


def test_no_duplicate_backbone_names_and_medical_ones_listed():
    assert len(ALL_BACKBONES) == len(set(ALL_BACKBONES))
    assert set(MEDICAL_BACKBONES) <= set(ALL_BACKBONES)
