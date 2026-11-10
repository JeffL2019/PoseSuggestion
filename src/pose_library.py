"""
Saves the pose library and looks up the pose of a library photo.

Each photo is identified by its file name and the zip file it came from, the same way
the scene index labels its results, so a retrieved background maps straight to its pose.
"""
from pathlib import Path

import numpy as np


def save_pose_library(path, rows):
    """
    Save the poses to one .npz file.

    Args:
        path (str | Path): Where to save the file. Folders are created if needed.
        rows (list[tuple]): (name, part, pose) for each photo that has a pose.

    Returns:
        Path: The saved file. It holds poses (N, 44), name, and part, all in the same order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        poses=np.stack([pose for _name, _part, pose in rows]).astype(np.float32),
        name=np.asarray([name for name, _part, _pose in rows], dtype=np.str_),
        part=np.asarray([part for _name, part, _pose in rows], dtype=np.str_),
    )
    return path


class PoseLibrary:
    """
    Looks up the pose of a library photo by its name and zip file.

    Attributes:
        poses (np.ndarray): (N, 44) pose vectors.
        names (np.ndarray): Photo name for each row.
        parts (np.ndarray): Zip file for each row.
    """

    def __init__(self, path):
        """
        Args:
            path (str | Path): The .npz file saved by save_pose_library.
        """
        with np.load(path) as saved:
            self.poses = saved["poses"]
            self.names = saved["name"]
            self.parts = saved["part"]
        self._rows = {(str(part), str(name)): i
                      for i, (name, part) in enumerate(zip(self.names, self.parts))}

    def get(self, name, part):
        """
        Get the pose of one photo.

        Args:
            name (str): Photo file name.
            part (str): Zip file the photo came from.

        Returns:
            np.ndarray: The 44-number pose vector, or None if no pose was found in that photo.
        """
        row = self._rows.get((part, name))
        return None if row is None else self.poses[row]
