from pathlib import Path

from sgt.gpu import driver_folder


def test_finds_the_folder_of_the_loaded_driver():
    maps = (
        "7f00-7f01 r-xp 00000000 08:20 11 /usr/lib/wsl/lib/libcuda.so.1\n"
        "7f02-7f03 rw-p 00000000 00:00 0\n"
        "7f04-7f05 r-xp 00000000 00:3a 12 /usr/lib/wsl/drivers/nv.inf_amd64_1/libcuda.so.1.1\n"
    )
    assert driver_folder(maps) == Path("/usr/lib/wsl/drivers/nv.inf_amd64_1")


def test_no_driver_loaded():
    assert driver_folder("7f02-7f03 rw-p 00000000 00:00 0\n") is None
