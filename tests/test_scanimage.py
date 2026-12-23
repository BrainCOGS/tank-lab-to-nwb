"""Reading ScanImage TIFF headers: every frame field, or a clear error."""

import numpy as np
import pytest
import tifffile

from tank_lab_to_nwb.imaging.scanimage import ScanImageError, read_acquisition, read_frames
from tests.synthetic_tiff import artist, description, embedded_settings, frame_pixels, mroi_software, software, write_acquisition, write_embedded_acquisition, write_stack


def test_frames_are_numbered_across_files_in_order(tmp_path):
    paths = write_acquisition(tmp_path, 10, frames_per_file=4)
    acquisition = read_acquisition(list(reversed(paths)))  # the order given doesn't matter
    assert [file.name for file in acquisition.files] == [path.name for path in paths]
    assert acquisition.frames["frame_number"].tolist() == list(range(1, 11))
    assert acquisition.frames["file_index"].tolist() == [0] * 4 + [1] * 4 + [2] * 2
    assert acquisition.frames["page_index"].tolist() == [0, 1, 2, 3] * 2 + [0, 1]
    assert acquisition.frames["timestamp"][3] == 0.06
    assert acquisition.epoch == "[2026  7 15 11 59 50.000]"


def test_single_frame_acquisition(tmp_path):
    acquisition = read_acquisition(write_acquisition(tmp_path, 1))
    assert acquisition.frames["frame_number"].tolist() == [1]
    assert acquisition.plane_frames(0).tolist() == [0]
    assert acquisition.plane_frames(1).tolist() == []


def test_i2c_packets_decode_to_block_trial_iteration(tmp_path):
    packets = {2: [(0.03, (1, 1, 595))], 3: [(0.05, (1, 1, 597)), (0.055, (2, 300, 65535))]}
    packets = write_acquisition(tmp_path, 4, packets=packets)
    found = read_acquisition(packets).packets
    assert found["frame_index"].tolist() == [1, 2, 2]
    assert found["block"].tolist() == [1, 1, 2]
    assert found["trial"].tolist() == [1, 1, 300]
    assert found["iteration"].tolist() == [595, 597, 65535]
    assert found["timestamp"].tolist() == [0.03, 0.05, 0.055]


def test_only_the_all_zero_packets_before_the_first_real_one_are_set_aside(tmp_path):
    # ViRMEn before October 2021 sent 0/0/0 until its first trial began.
    packets = {1: [(0.001, (0, 0, 0))], 2: [(0.03, (1, 1, 1))], 3: [(0.05, (0, 0, 0))]}
    acquisition = read_acquisition(write_acquisition(tmp_path, 4, packets=packets))
    assert acquisition.idle_packet_times == (0.001,)
    assert acquisition.packets["timestamp"].tolist() == [0.03, 0.05]
    assert acquisition.packets["frame_index"].tolist() == [1, 2]


@pytest.mark.parametrize("packet", [(0, 0, 0), (1, 0, 0), (0, 0, 5)])
def test_packets_are_kept_when_nothing_real_follows_or_they_are_not_all_zero(tmp_path, packet):
    acquisition = read_acquisition(write_acquisition(tmp_path, 2, packets={1: [(0.001, packet)]}))
    assert acquisition.idle_packet_times == () and acquisition.packets["timestamp"].tolist() == [0.001]


def test_no_packets_gives_empty_columns(tmp_path):
    found = read_acquisition(write_acquisition(tmp_path, 2)).packets
    assert found["timestamp"].size == 0 and found["iteration"].size == 0


def test_a_negative_packet_time_is_kept(tmp_path):
    # ScanImage stores packets from just before the trigger on the first frame.
    found = read_acquisition(write_acquisition(tmp_path, 1, packets={1: [(-0.5, (2, 93, 209))]})).packets
    assert found["timestamp"].tolist() == [-0.5]


def test_a_packet_with_the_wrong_length_is_an_error(tmp_path):
    paths = write_acquisition(tmp_path, 1, raw_i2c={1: "{{0.1, [1,0,1]} }"})
    with pytest.raises(ScanImageError, match="3 bytes"):
        read_acquisition(paths)


def test_space_separated_packet_bytes_from_older_scanimage(tmp_path):
    paths = write_acquisition(tmp_path, 1, raw_i2c={1: "{{0.1, [1 0 2 0 3 0]} }"})
    packets = read_acquisition(paths).packets
    assert (packets["block"].item(), packets["trial"].item(), packets["iteration"].item()) == (1, 2, 3)


def test_unreadable_i2c_text_is_an_error(tmp_path):
    paths = write_acquisition(tmp_path, 1, raw_i2c={1: "{{oops, [1,0,1,0,1,0]} }"})
    with pytest.raises(ScanImageError, match="I2CData"):
        read_acquisition(paths)


def test_an_unknown_header_field_is_an_error_not_a_silent_drop(tmp_path):
    paths = write_acquisition(tmp_path, 1, extra="newField = 3\n")
    with pytest.raises(ScanImageError, match="newField"):
        read_acquisition(paths)


def test_a_used_aux_trigger_is_an_error_not_a_silent_drop(tmp_path):
    paths = write_acquisition(tmp_path, 1, aux="[0.5]")
    with pytest.raises(ScanImageError, match="auxTrigger0"):
        read_acquisition(paths)


def test_missing_frames_are_an_error(tmp_path):
    paths = write_acquisition(tmp_path, 6, frames_per_file=2, skip_frames=(3, 4))
    with pytest.raises(ScanImageError, match="frame 5 follows frame 2"):
        read_acquisition(paths)


def test_a_missing_file_is_an_error(tmp_path):
    paths = write_acquisition(tmp_path, 6, frames_per_file=2)
    with pytest.raises(ScanImageError, match="file 00001, 00003"):
        read_acquisition([paths[0], paths[2]])


def test_a_file_cut_off_inside_a_frame_is_an_error(tmp_path):
    paths = write_acquisition(tmp_path, 4)
    with tifffile.TiffFile(paths[0]) as tif:
        offset = tif.pages[3].dataoffsets[0]
    with open(paths[0], "r+b") as file:
        file.truncate(offset + 1)
    with pytest.raises(ScanImageError):
        read_acquisition(paths)


def test_a_file_without_scanimage_metadata_is_an_error(tmp_path):
    # The pipeline's per-ROI copies look like this.
    path = tmp_path / "copy_00001.tif"
    tifffile.imwrite(path, frame_pixels(1), description="frameNumbers = 1\n", metadata=None)
    with pytest.raises(ScanImageError, match="original acquisition"):
        read_acquisition([path])


def test_two_epochs_are_an_error(tmp_path):
    first = write_acquisition(tmp_path, 2, frames_per_file=2, stem="a_00001")
    (tmp_path / "b").mkdir()
    second = write_acquisition(tmp_path / "b", 4, frames_per_file=2, stem="a_00001", epoch="[2026  7 15 11 59 51.000]")
    second[0].unlink()
    with pytest.raises(ScanImageError, match="epoch"):
        read_acquisition([first[0], tmp_path / "b" / "a_00001_00002.tif"])


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"SI.hChannels.channelSave": "[2 1]"}, "channel"),
        ({"SI.hScan2D.logAverageFactor": "2"}, "logAverageFactor"),
        ({"SI.hStackManager.framesPerSlice": "2"}, "framesPerSlice"),
        ({"SI.hStackManager.numFramesPerVolumeWithFlyback": "3"}, "flyback"),
        ({"SI.hFastZ.discardFlybackFrames": "true"}, "flyback"),
        ({"SI.hStackManager.zs": "[10 50 90]"}, "zs"),
        ({"SI.hRoiManager.linesPerFrame": "5"}, "linesPerFrame"),
        ({"SI.hStackManager.zs": None}, "zs"),
    ],
)
def test_layouts_the_converter_cannot_map_are_errors(tmp_path, override, message):
    with pytest.raises(ScanImageError, match=message):
        read_acquisition(write_acquisition(tmp_path, 2, software_text=software(**override)))


def test_several_rois_are_an_error_until_they_are_supported(tmp_path):
    paths = write_acquisition(tmp_path, 2, artist_text=artist(n_rois=3))
    with pytest.raises(ScanImageError, match="3 ROIs"):
        read_acquisition(paths)


def test_one_roi_with_mroi_enabled_is_fine(tmp_path):
    text = software(**{"SI.hRoiManager.mroiEnable": "1"})
    assert read_acquisition(write_acquisition(tmp_path, 2, software_text=text)).layout.n_planes == 2


def test_a_single_slice_movie_counted_in_frames_per_slice(tmp_path):
    """Without a stack, framesPerSlice is the length of the movie: ScanImage logs one page per time point."""
    one = {"SI.hStackManager.actualNumSlices": "1", "SI.hStackManager.numFramesPerVolumeWithFlyback": "1", "SI.hStackManager.zs": "-35", "SI.hStackManager.numVolumes": "1"}
    paths = write_acquisition(tmp_path, 7, software_text=software(**one, **{"SI.hStackManager.framesPerSlice": "1e+06"}))
    acquisition = read_acquisition(paths)
    assert acquisition.layout.n_planes == 1
    assert acquisition.layout.n_volumes == 1e6
    assert acquisition.frames["timestamp"].size == 7


def test_more_frames_than_a_single_slice_movie_requested_are_an_error(tmp_path):
    one = {"SI.hStackManager.actualNumSlices": "1", "SI.hStackManager.numFramesPerVolumeWithFlyback": "1", "SI.hStackManager.zs": "-35", "SI.hStackManager.numVolumes": "1"}
    with pytest.raises(ScanImageError, match="header requested 5"):
        read_acquisition(write_acquisition(tmp_path, 7, software_text=software(**one, **{"SI.hStackManager.framesPerSlice": "5"})))


def test_layout_values(tmp_path):
    layout = read_acquisition(write_acquisition(tmp_path, 2)).layout
    assert layout.n_planes == 2
    assert layout.zs_um == (10.0, 50.0)
    assert layout.frame_shape == (3, 4)
    assert layout.frame_period == 0.02
    assert layout.volume_rate == 25.0
    assert layout.line_period == 6.3e-05
    assert layout.field_of_view_um == (120.0, 120.0)
    assert layout.pixel_size_um == (30.0, 40.0)
    assert layout.version == "2022"


def test_single_plane_has_a_scalar_z(tmp_path):
    text = software(**{"SI.hStackManager.zs": "30", "SI.hStackManager.actualNumSlices": "1", "SI.hStackManager.numFramesPerVolumeWithFlyback": "1"})
    acquisition = read_acquisition(write_acquisition(tmp_path, 3, software_text=text))
    assert acquisition.layout.zs_um == (30.0,)
    assert acquisition.plane_frames(0).tolist() == [0, 1, 2]


def test_planes_take_every_nth_frame_and_a_partial_last_volume_is_kept(tmp_path):
    acquisition = read_acquisition(write_acquisition(tmp_path, 5, frames_per_file=2))
    assert acquisition.plane_frames(0).tolist() == [0, 2, 4]
    assert acquisition.plane_frames(1).tolist() == [1, 3]


def test_a_plane_outside_the_stack_is_an_error(tmp_path):
    acquisition = read_acquisition(write_acquisition(tmp_path, 2))
    for plane in (-1, 2):
        with pytest.raises(IndexError):
            acquisition.plane_frames(plane)


def test_read_frames_returns_exact_pixels_across_files(tmp_path):
    acquisition = read_acquisition(write_acquisition(tmp_path, 5, frames_per_file=2))
    frames = read_frames(acquisition, [0, 2, 4])
    assert frames.dtype == np.int16
    for got, number in zip(frames, (1, 3, 5)):
        np.testing.assert_array_equal(got, frame_pixels(number))


def test_read_frames_of_nothing_keeps_the_frame_shape(tmp_path):
    acquisition = read_acquisition(write_acquisition(tmp_path, 2))
    assert read_frames(acquisition, []).shape == (0, 3, 4)


def test_no_files_is_an_error():
    with pytest.raises(ScanImageError, match="no TIFF"):
        read_acquisition([])


def _split_software(frames_per_file=4, **overrides):
    return software(**{"SI.hScan2D.logFramesPerFile": str(frames_per_file), **overrides})


def test_a_later_file_left_off_the_list_is_an_error(tmp_path):
    paths = write_acquisition(tmp_path, 10, frames_per_file=4)
    with pytest.raises(ScanImageError, match=paths[2].name):
        read_acquisition(paths[:2])


def test_a_later_file_missing_from_disk_is_an_error_when_the_last_file_is_full(tmp_path):
    paths = write_acquisition(tmp_path, 10, frames_per_file=4, software_text=_split_software())
    paths[2].unlink()
    with pytest.raises(ScanImageError, match="full"):
        read_acquisition(paths[:2])


def test_a_short_last_file_ends_the_acquisition(tmp_path):
    paths = write_acquisition(tmp_path, 10, frames_per_file=4, software_text=_split_software())
    assert read_acquisition(paths).frames["frame_number"].size == 10


def test_a_full_last_file_is_fine_when_every_requested_volume_was_saved(tmp_path):
    text = _split_software(**{"SI.hStackManager.numVolumes": "6"})
    paths = write_acquisition(tmp_path, 12, frames_per_file=4, software_text=text)
    assert read_acquisition(paths).frames["frame_number"].size == 12


def test_a_full_last_file_short_of_the_requested_volumes_is_an_error(tmp_path):
    text = _split_software(**{"SI.hStackManager.numVolumes": "7"})
    paths = write_acquisition(tmp_path, 12, frames_per_file=4, software_text=text)
    with pytest.raises(ScanImageError, match="full"):
        read_acquisition(paths)


def test_an_unsplit_acquisition_has_no_full_last_file(tmp_path):
    paths = write_acquisition(tmp_path, 4, frames_per_file=4)  # logFramesPerFile is Inf
    assert len(read_acquisition(paths).files) == 1


def test_other_files_beside_an_acquisition_are_ignored(tmp_path):
    paths = write_acquisition(tmp_path, 3, frames_per_file=4)
    write_acquisition(tmp_path, 3, frames_per_file=4, stem="other_00001")
    (tmp_path / "mouse_00001_notes.tif").write_bytes(b"")
    assert len(read_acquisition(paths).files) == 1


@pytest.mark.parametrize("name", ["SI.hScan2D.logFramesPerFile", "SI.hStackManager.numVolumes"])
def test_a_header_without_what_completeness_needs_is_an_error(tmp_path, name):
    paths = write_acquisition(tmp_path, 3, software_text=software(**{name: None}))
    with pytest.raises(ScanImageError, match=name.removeprefix("SI.")):
        read_acquisition(paths)



@pytest.mark.parametrize("other_frame, message", [(None, "incomplete channel pair"), (2, "channel 2 header differs")])
def test_rejects_broken_channel_pairs(tmp_path, other_frame, message):
    path = tmp_path / "mouse_00001_00001.tif"
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        writer.write(
            frame_pixels(1),
            description=description(1),
            software=software(**{"SI.hChannels.channelSave": "[1 2]"}),
            extratags=[(315, "s", 0, artist(), True)],
            metadata=None,
        )
        if other_frame is not None:
            writer.write(frame_pixels(other_frame), description=description(other_frame), metadata=None)
    with pytest.raises(ScanImageError, match=message):
        read_acquisition([path])


class TestSettingsInEachPage:
    """ScanImage 5.1 (2017 to 2019 recordings) has no Software or Artist tag and saves a page as many strips."""

    def test_frames_packets_and_pixels_are_read(self, tmp_path):
        paths = write_embedded_acquisition(tmp_path, 6, packets={2: [(0.03, (1, 1, 7))]})
        with tifffile.TiffFile(paths[0]) as tif:
            assert len(tif.pages[0].dataoffsets) == 4
        acquisition = read_acquisition(paths)
        assert acquisition.frames["frame_number"].tolist() == [1, 2, 3, 4, 5, 6]
        assert [acquisition.packets[name].tolist() for name in ("block", "trial", "iteration")] == [[1], [1], [7]]
        np.testing.assert_array_equal(read_frames(acquisition, [0, 5]), [frame_pixels(1, 8, 4), frame_pixels(6, 8, 4)])
        assert acquisition.layout.version == "'5.1'" and acquisition.layout.n_planes == 1
        assert "SI.hRoiManager.scanFrameRate = 50" in acquisition.files[0].software

    def test_no_size_is_invented(self, tmp_path):
        acquisition = read_acquisition(write_embedded_acquisition(tmp_path, 2))
        assert acquisition.layout.pixel_size_um is None and acquisition.fields[0].size_um is None

    @pytest.mark.parametrize("override, message", [
        ({"VERSION_MAJOR": "'5.2'"}, "only 5.1 has been checked"),
        ({"hFastZ.enable": "true"}, "several planes"),
        ({"hStackManager.numSlices": "3"}, "several planes"),
        ({"hScan2D.logAverageFactor": "2"}, "only 1 is supported"),
        ({"hChannels.channelSave": "[1;2]"}, "channel"),
    ])
    def test_what_was_not_checked_is_refused(self, tmp_path, override, message):
        paths = write_embedded_acquisition(tmp_path, 2, settings=lambda number: embedded_settings(**override))
        with pytest.raises(ScanImageError, match=message):
            read_acquisition(paths)

    def test_settings_that_change_between_pages_are_refused(self, tmp_path):
        paths = write_embedded_acquisition(tmp_path, 3, settings=lambda number: embedded_settings(**{"hRoiManager.scanFrameRate": str(50 + number // 3)}))
        with pytest.raises(ScanImageError, match="page 2: its ScanImage settings differ"):
            read_acquisition(paths)


def _software_2018a(**overrides):
    absent = dict.fromkeys(("SI.hStackManager.actualNumSlices", "SI.hStackManager.numFramesPerVolumeWithFlyback", "SI.hStackManager.numVolumes"))
    return mroi_software(**{
        **absent, "SI.VERSION_MAJOR": "'2018a'", "SI.hFastZ.enable": "true", "SI.hFastZ.numFramesPerVolume": "1",
        "SI.hFastZ.numVolumes": "100000", "SI.hStackManager.numSlices": "500", **overrides,
    })


class TestScanImage2018a:
    """2018a has no actualNumSlices, and its volume settings are under hFastZ."""

    rois = [{"rows": 3}, {"rows": 3}]

    def test_reads_a_movie_of_one_plane_with_several_rois(self, tmp_path):
        layout = read_acquisition(write_stack(tmp_path, 6, self.rois, software_text=_software_2018a())).layout
        assert (layout.n_planes, layout.n_volumes, layout.version) == (1, 100000, "'2018a'")
        assert [roi.rows for roi in layout.rois] == [(0, 3), (5, 8)]

    @pytest.mark.parametrize("override", [{"SI.hFastZ.numFramesPerVolume": "2"}, {"SI.hStackManager.framesPerSlice": "3"}])
    def test_refuses_a_stack(self, tmp_path, override):
        paths = write_stack(tmp_path, 6, self.rois, software_text=_software_2018a(**override))
        with pytest.raises(ScanImageError, match="2018a stacks of several planes"):
            read_acquisition(paths)

    def test_refuses_several_depths(self, tmp_path):
        paths = write_stack(tmp_path, 6, self.rois, software_text=_software_2018a(**{"SI.hStackManager.zs": "[10 50]"}))
        with pytest.raises(ScanImageError, match="lists 2 depths for 1 plane"):
            read_acquisition(paths)

    def test_other_versions_without_the_plane_count_are_still_refused(self, tmp_path):
        paths = write_stack(tmp_path, 6, self.rois, software_text=_software_2018a(**{"SI.VERSION_MAJOR": "'2019a'"}))
        with pytest.raises(ScanImageError, match="no hStackManager.actualNumSlices"):
            read_acquisition(paths)
