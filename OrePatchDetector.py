"""
Turns the map's resource tiles (/scan_ore) into patches: clusters of the same ore (or trees), each with a convex
hull, a centre and a size. The env adds the centres to the graph as nodes, and ActionMasking uses the hulls for
"can a drill go here" and "is there something to mine here".
"""
import numpy as np
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN
from shapely.geometry import Point, Polygon


class OrePatchDetector:
    def __init__(self, ore_data, eps=5.0, min_samples=3):
        """
        ore_data:    list of dicts with 'name', 'x', 'y' (and 'type' for trees), as /scan_ore sends them
        eps:         max distance between two tiles of the same patch (DBSCAN)
        min_samples: tiles needed to form a patch
        """
        self.ore_data = ore_data
        self.eps = eps
        self.min_samples = min_samples
        self.patches = []

    def process_patches(self, tree_gap=10.0):
        """
        Clusters the tiles per resource and returns the patches (also kept in self.patches).
        tree_gap: max distance between two trees of the same forest (trees are much sparser than ore).
        """
        groups = {}

        # All tree species count as one kind of resource: "tree"
        for entity in self.ore_data:
            is_tree = entity.get('type') == 'tree' or 'tree' in entity['name']
            group_key = 'tree' if is_tree else entity['name']

            if group_key not in groups:
                groups[group_key] = []
            groups[group_key].append([entity['x'], entity['y']])

        for group_key, positions in groups.items():
            positions = np.array(positions)

            # Ore tiles on our maps always touch, trees have gaps, so forests get a bigger eps
            if group_key == 'tree':
                current_eps = tree_gap
                current_min_samples = 5
            else:
                current_eps = self.eps
                current_min_samples = self.min_samples

            clustering = DBSCAN(eps=current_eps, min_samples=current_min_samples).fit(positions)
            labels = clustering.labels_

            for label in set(labels):
                if label == -1:  # DBSCAN's "noise": tiles that belong to no patch
                    continue

                cluster_points = positions[labels == label]
                if len(cluster_points) < 3:  # a hull needs at least 3 points
                    continue

                try:
                    hull = ConvexHull(cluster_points)
                    hull_points = cluster_points[hull.vertices]
                    polygon = Polygon(hull_points)

                    self.patches.append({
                        'ore_type': group_key,  # 'iron-ore', 'crude-oil', 'tree', ...
                        'boundary': hull_points.tolist(),
                        'polygon': polygon,
                        'center': cluster_points.mean(axis=0).tolist(),
                        'size': len(cluster_points)
                    })
                except Exception:
                    continue  # all points on one line (no area): not a usable patch

        return self.patches

    def is_position_in_patch(self, x, y, patches=None, ore_type=None):
        """
        The patches whose hull contains (x, y), optionally only of `ore_type` (empty list = none).
        patches: which patches to test (default: this detector's own).
        Every patch remembers its answers (patch['seen']): the masks ask about every cell in view on every step, and
        shapely needs a few microseconds each time. Patches don't move, and every map scan makes new ones
        (environment._scan_resources), so an old answer can't be wrong.
        """
        if patches is None:
            patches = self.patches

        spot, point = (x, y), None
        matches = []

        for patch in patches:
            if ore_type and patch['ore_type'] != ore_type:
                continue

            seen = patch.setdefault('seen', {})  # (x, y) -> is it inside the hull
            if spot not in seen:
                if point is None:
                    point = Point(x, y)
                seen[spot] = patch['polygon'].contains(point)
            if seen[spot]:
                matches.append(patch)

        return matches


if __name__ == "__main__":
    # Quick look at a running server's patches (the first actor's server by default)
    from RunConfig import Config
    from rcon_bridge.rcon_bridge import Rcon_reciever

    cfg = Config()
    receiver = Rcon_reciever(cfg.RCON_HOST, cfg.RCON_PASSWORD, cfg.RCON_PORT)
    try:
        receiver.connect()
        ores = receiver.scan_ore()
    except Exception as e:
        print(f"Failed to connect to RCON or fetch ores: {e}")
        ores = []

    patches = OrePatchDetector(ores, eps=5.0, min_samples=3).process_patches()
    print(f"Found {len(patches)} ore patches\n")
    for i, patch in enumerate(patches):
        print(f"Patch {i + 1}: {patch['ore_type']}, {patch['size']} tiles, centre {patch['center']}, "
              f"{len(patch['boundary'])} hull points")
