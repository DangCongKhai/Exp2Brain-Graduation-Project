"""Cropped 4 mm MNI activation maps from peak coordinates."""

import numpy as np
from nimare.utils import tal2mni

from src.maps.activation_volume import (
    CROP_SHAPE,
    FULL_SHAPE,
    apply_brain_mask,
    build_cropped_activation_volume,
    coordinates_to_mni,
    crop_activation_volume,
    millimetres_to_voxel,
    rasterize_mni_coordinates,
    voxel_to_millimetres,
    write_activation_maps,
)
from src.models.decoder import BrainDecoder, SimpleConvResBlock3D, build_output_activation
import torch


def test_crop_activation_volume_has_decoder_shape():
    full_volume = np.zeros(FULL_SHAPE, dtype=np.float32)
    cropped = crop_activation_volume(full_volume)
    assert cropped.shape == CROP_SHAPE
    assert cropped.shape == (40, 48, 40)


def test_mni_peak_on_voxel_center_is_full_grid_maximum():
    voxel_i, voxel_j, voxel_k = 23, 27, 23
    peak = voxel_to_millimetres(voxel_i, voxel_j, voxel_k)
    assert millimetres_to_voxel(*peak) == (voxel_i, voxel_j, voxel_k)

    full_volume, n_in_grid, n_out_of_grid = rasterize_mni_coordinates([peak])
    assert n_in_grid == 1
    assert n_out_of_grid == 0
    assert full_volume.shape == FULL_SHAPE
    maximum_index = np.unravel_index(int(np.argmax(full_volume)), FULL_SHAPE)
    assert maximum_index == (voxel_i, voxel_j, voxel_k)
    assert np.isclose(full_volume[maximum_index], 1.0, atol=1e-5)


def test_talairach_peak_moves_relative_to_mni():
    peak = (0.0, 0.0, 0.0)
    mni_from_talairach = coordinates_to_mni([peak], "Talairach")[0]
    expected = tuple(float(value) for value in tal2mni(np.array([peak]))[0])
    assert mni_from_talairach == expected
    assert mni_from_talairach != peak

    mni_volume, _, _ = rasterize_mni_coordinates([peak])
    talairach_volume, _, _ = rasterize_mni_coordinates(
        coordinates_to_mni([peak], "Talairach")
    )
    assert not np.allclose(mni_volume, talairach_volume)

    talairach_maximum = np.unravel_index(int(np.argmax(talairach_volume)), FULL_SHAPE)
    expected_voxel = millimetres_to_voxel(*expected)
    assert talairach_maximum == expected_voxel


def test_unknown_space_matches_mni_path():
    peak = voxel_to_millimetres(20, 30, 18)
    unknown = build_cropped_activation_volume([peak], "unknown")
    mni = build_cropped_activation_volume([peak], "MNI")
    assert unknown is not None
    assert mni is not None
    unknown_volume, _, _ = unknown
    mni_volume, _, _ = mni
    assert np.array_equal(unknown_volume, mni_volume)


def test_out_of_grid_peaks_are_skipped():
    built = build_cropped_activation_volume([(400.0, 400.0, 400.0)], "MNI")
    assert built is None


def test_apply_brain_mask_zeros_masked_voxels_and_keeps_shape():
    volume = np.ones(FULL_SHAPE, dtype=np.float32)
    brain_mask = np.zeros(FULL_SHAPE, dtype=np.float32)
    brain_mask[10, 20, 15] = 1.0
    masked = apply_brain_mask(volume, brain_mask)
    assert masked.shape == FULL_SHAPE
    assert masked[10, 20, 15] == 1.0
    assert float(masked.sum()) == 1.0


def test_mask_then_crop_equals_crop_then_mask():
    volume = np.arange(np.prod(FULL_SHAPE), dtype=np.float32).reshape(FULL_SHAPE)
    brain_mask = np.zeros(FULL_SHAPE, dtype=np.float32)
    brain_mask[5:40, 8:50, 2:40] = 1.0
    mask_then_crop = crop_activation_volume(apply_brain_mask(volume, brain_mask))
    crop_then_mask = apply_brain_mask(
        crop_activation_volume(volume), crop_activation_volume(brain_mask)
    )
    assert np.array_equal(mask_then_crop, crop_then_mask)


def test_masked_peak_keeps_decoder_shape():
    peak = voxel_to_millimetres(23, 27, 23)
    brain_mask = np.zeros(FULL_SHAPE, dtype=np.float32)
    brain_mask[20:27, 24:31, 20:27] = 1.0
    built = build_cropped_activation_volume([peak], "MNI", brain_mask=brain_mask)
    assert built is not None
    cropped, n_in_grid, n_out_of_grid = built
    assert cropped.shape == CROP_SHAPE
    assert n_in_grid == 1
    assert n_out_of_grid == 0
    assert float(np.max(cropped)) > 0


def test_volume_all_zero_after_mask_is_skipped():
    peak = voxel_to_millimetres(23, 27, 23)
    brain_mask = np.zeros(FULL_SHAPE, dtype=np.float32)
    built = build_cropped_activation_volume([peak], "MNI", brain_mask=brain_mask)
    assert built is None


def test_write_activation_maps_saves_cropped_npy_and_index(tmp_path):
    peak = voxel_to_millimetres(23, 27, 23)
    records = [
        {
            "pmid": 123,
            "pmcid": 456,
            "table_id": "t1",
            "block_id": "faces_gt_shapes",
            "split": "train",
            "coordinates": [list(peak)],
            "coordinate_space": "unknown",
        }
    ]
    brain_mask = np.ones(FULL_SHAPE, dtype=np.float32)
    index_rows = write_activation_maps(records, tmp_path, brain_mask=brain_mask)
    assert len(index_rows) == 1
    row = index_rows[0]
    assert row["assumed_mni"] is True
    assert row["coordinate_space"] == "unknown"
    assert row["output_shape"] == [40, 48, 40]
    npy_path = tmp_path / row["npy_path"]
    assert npy_path.exists()
    volume = np.load(npy_path)
    assert volume.shape == (40, 48, 40)
    assert volume.dtype == np.float32
    mask_path = tmp_path / "brain_mask.npy"
    assert mask_path.exists()
    saved_mask = np.load(mask_path)
    assert saved_mask.shape == CROP_SHAPE
    assert saved_mask.dtype == np.float32
    assert float(saved_mask.min()) == 1.0


def test_write_activation_maps_skips_nonpeak_roles(tmp_path):
    peak = voxel_to_millimetres(23, 27, 23)
    records = [
        {
            "pmid": 25566037,
            "pmcid": 1,
            "table_id": "T1",
            "block_id": "rois",
            "split": "val",
            "coordinates": [list(peak)],
            "coordinate_space": "MNI",
            "target_role": "roi_catalog",
        },
        {
            "pmid": 27806119,
            "pmcid": 2,
            "table_id": "t002",
            "block_id": "optodes",
            "split": "val",
            "coordinates": [list(peak)],
            "coordinate_space": "MNI",
            "target_role": "instrument_geometry",
        },
    ]
    brain_mask = np.ones(FULL_SHAPE, dtype=np.float32)
    index_rows = write_activation_maps(records, tmp_path, brain_mask=brain_mask)
    assert index_rows == []
    assert list(tmp_path.glob("*/*.npy")) == []


def test_brain_decoder_matches_cropped_map_shape():
    decoder = BrainDecoder(64, 1)
    prediction = decoder(torch.rand(2, 64, 4, 5, 4))
    assert prediction.shape == (2, 1, 40, 48, 40)


def test_simple_conv_block_skips_batchnorm_by_default():
    torch.manual_seed(0)
    block = SimpleConvResBlock3D(4, 1, torch.nn.Identity())
    assert block.use_batchnorm is False
    inputs = torch.rand(2, 4, 6, 6, 6) * 5 + 3
    with torch.no_grad():
        assert torch.equal(block(inputs), block.conv1(inputs))


def test_simple_conv_block_applies_batchnorm_when_enabled():
    torch.manual_seed(0)
    block = SimpleConvResBlock3D(4, 1, torch.nn.Identity(), use_batchnorm=True).train()
    inputs = torch.rand(2, 4, 6, 6, 6) * 5 + 3
    with torch.no_grad():
        output = block(inputs)
    # Training-mode BatchNorm with gamma=1, beta=0 gives mean 0 and std 1.
    assert abs(float(output.mean())) < 1e-4
    assert abs(float(output.std(unbiased=False)) - 1.0) < 1e-3


def test_output_batchnorm_switch():
    with_bn = BrainDecoder(64, 1, output_batchnorm=True)
    without_bn = BrainDecoder(64, 1, output_batchnorm=False)
    assert with_bn.out.use_batchnorm is True
    assert without_bn.out.use_batchnorm is False
    for decoder in (with_bn, without_bn):
        for hidden in (decoder.trans_1, decoder.trans_2, decoder.trans_3):
            assert isinstance(hidden.bn1, torch.nn.BatchNorm3d)
    prediction = without_bn(torch.rand(2, 64, 4, 5, 4))
    assert prediction.shape == (2, 1, 40, 48, 40)


def test_output_activation_ranges():
    values = torch.tensor([-1.0, 0.5, 2.0])
    assert torch.equal(build_output_activation("none")(values), values)
    sigmoid = build_output_activation("sigmoid")(values)
    assert bool((sigmoid > 0).all() and (sigmoid < 1).all())
    hardtanh = build_output_activation("hardtanh_0_1")(values)
    assert float(hardtanh.min()) >= 0.0
    assert float(hardtanh.max()) <= 1.0
    for output_activation in ("none", "sigmoid"):
        prediction = BrainDecoder(64, 1, output_activation=output_activation)(
            torch.rand(1, 64, 4, 5, 4)
        )
        assert prediction.shape == (1, 1, 40, 48, 40)
        if output_activation == "sigmoid":
            assert bool((prediction.detach() > 0).all() and (prediction.detach() < 1).all())
