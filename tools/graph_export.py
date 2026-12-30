"""
Exports the factory on a running server as a yEd graph (GraphML), with Factorio's icons on the nodes and
Edging.py's connections as arrows. Handy for checking by eye what the functional hypergraph is built from.

    python tools/graph_export.py          # first actor's server (RCON settings from RunConfig) -> yED_Factory.graphml

Icons come from docs/images/ (same names as on the wiki); anything missing there is fetched from wiki.factorio.com.
"""
import base64
import html
import os
import sys
import urllib.request
from typing import Union, Sequence, List, Dict, Any

import networkx as nx

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
IMAGE_DIR = os.path.join(REPO_DIR, "docs", "images")

import Edging  # noqa: E402 (needs the repo on sys.path first)
from RunConfig import Config  # noqa: E402
from rcon_bridge.rcon_bridge import Rcon_reciever  # noqa: E402

scale_factor = 64  # graph pixels per Factorio tile
resources_map = {}  # machine_name -> base64 image (each icon is embedded once)


def _wiki_name(machine_name):
    """The icon's file name on the wiki (without .png): "assembling-machine-1" -> "Assembling_machine_1"."""
    if machine_name == "pump":
        return "thumb/Pump.png/48px-Pump"
    if machine_name == "offshore-pump":
        return "thumb/Offshore_pump.png/48px-Offshore_pump"
    if machine_name == "long-handed-inserter":
        return "Long-handed_inserter"
    if "turbo" in machine_name:  # no turbo icons on the wiki: use the express ones
        machine_name = machine_name.replace("turbo", "express")
    return machine_name.replace('-', '_').capitalize()


def get_base64_image(machine_name):
    """The entity's icon as base64: docs/images/ first, else downloaded from the wiki. None if neither works."""
    if machine_name in resources_map:
        return resources_map[machine_name]

    formatted_name = _wiki_name(machine_name)
    local = os.path.join(IMAGE_DIR, machine_name.replace("turbo", "express").replace('-', '_').capitalize() + ".png")
    try:
        if os.path.exists(local):
            with open(local, "rb") as f:
                image_data = f.read()
        else:
            print(f"Downloading: {formatted_name}...")
            req = urllib.request.Request(f"https://wiki.factorio.com/images/{formatted_name}.png",
                                         headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=10) as response:
                image_data = response.read()
    except Exception as e:
        print(f"No icon for {machine_name} ({e})")
        resources_map[machine_name] = None
        return None
    resources_map[machine_name] = base64.b64encode(image_data).decode('utf-8')
    return resources_map[machine_name]


# Not used anywhere anymore, kept around for lookup purposes
def save_graph_ml(G, labels: Union[Sequence, Any], label_name: str, save_path: str):
    """
    Attach node labels (predicted or true) to a copy of G and write as GraphML.
    labels: 1D tensor/list/array aligned with integer node ids.
    """
    try:
        import torch
        if isinstance(labels, torch.Tensor):
            labels_list = labels.view(-1).tolist()
        else:
            labels_list = list(labels)
    except ImportError:
        labels_list = list(labels)

    G_copy = G.copy()
    for i, node in enumerate(G_copy.nodes()):
        if i < len(labels_list):
            G_copy.nodes[node][label_name] = str(int(labels_list[i]))
        else:
            G_copy.nodes[node][label_name] = "0"
    nx.write_graphml(G_copy, save_path)
    print(f"Saved graph to {save_path}")


def create_factorio_graphml(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]],
                            file_name: str = 'yED_Factory.graphml'):
    """
    Writes a yEd GraphML file: every entity as an image node at its world position (scaled), every Edging.py
    edge as an arrow. The images are embedded, so the file opens anywhere.
    """

    header = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<graphml xmlns="http://graphml.graphdrawing.org/xmlns" 
    xmlns:y="http://www.yworks.com/xml/graphml" 
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" 
    xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://www.yworks.com/xml/schema/graphml/1.1/ygraphml.xsd">
  <key for="node" id="d_graphics" yfiles.type="nodegraphics"/>
  <key for="edge" id="d_edge_graphics" yfiles.type="edgegraphics"/>
  <key for="graphml" id="d_resources" yfiles.type="resources"/>
  <graph edgedefault="directed" id="G">
"""

    nodes_xml = ""
    coord_to_id = {}

    print(f"Generating XML for {len(nodes)} nodes...")
    for i, entity in enumerate(nodes):
        machine_name = entity.get('machine_name', 'unknown')

        get_base64_image(machine_name)

        x = entity.get('x', 0)
        y = entity.get('y', 0)

        coord_to_id[(x, y)] = f"n{i}"

        x_pos = x * scale_factor
        y_pos = y * scale_factor

        label = machine_name
        if 'recipe_name' in entity and entity['recipe_name'] != 'No Recipe':
            label += f"\n({entity['recipe_name']})"

        nodes_xml += f"""
    <node id="n{i}">
      <data key="d_graphics">
        <y:ImageNode>
          <y:Geometry height="50.0" width="50.0" x="{x_pos}" y="{y_pos}"/>
          <y:Fill color="#FFFFFF" transparent="true"/>
          <y:BorderStyle hasColor="false" type="line" width="1.0"/>
          <y:NodeLabel visible="true" alignment="center" autoSizePolicy="content" fontFamily="Dialog" fontSize="12" fontStyle="plain" modelName="sandwich" modelPosition="s">{html.escape(label)}</y:NodeLabel>
          <y:Image alphaImage="true" refid="{machine_name}"/>
        </y:ImageNode>
      </data>
    </node>"""

    edges_xml = ""
    print(f"Generating XML for {len(edges)} edges...")

    for i, edge in enumerate(edges):
        src_coord = (edge['from_x'], edge['from_y'])
        tgt_coord = (edge['to_x'], edge['to_y'])

        if src_coord in coord_to_id and tgt_coord in coord_to_id:
            src_id = coord_to_id[src_coord]
            tgt_id = coord_to_id[tgt_coord]

            edges_xml += f"""
    <edge id="e{i}" source="{src_id}" target="{tgt_id}">
      <data key="d_edge_graphics">
        <y:PolyLineEdge>
          <y:Path sx="0.0" sy="0.0" tx="0.0" ty="0.0"/>
          <y:LineStyle color="#000000" type="line" width="1.0"/>
          <y:Arrows source="none" target="standard"/>
          <y:BendStyle smoothed="false"/>
        </y:PolyLineEdge>
      </data>
    </edge>"""

    # The images, referenced by the nodes' refid
    resources_xml = "<data key=\"d_resources\">\n<y:Resources>\n"
    for name, b64_data in resources_map.items():
        if b64_data:
            resources_xml += f"""<y:Resource id="{name}" type="java.awt.image.BufferedImage" xml:space="preserve">{b64_data}</y:Resource>\n"""
    resources_xml += "</y:Resources>\n</data>\n"

    footer = """
  </graph>
  %s
</graphml>
""" % resources_xml

    with open(file_name, 'w') as f:
        f.write(header + nodes_xml + edges_xml + footer)

    print("-" * 30)
    print(f"Success! Created '{file_name}' with {len(nodes)} nodes and {len(edges)} edges.")


if __name__ == "__main__":
    cfg = Config()
    receiver = Rcon_reciever(cfg.RCON_HOST, cfg.RCON_PASSWORD, cfg.RCON_PORT)

    try:
        print("Connecting to Factorio RCON...")
        receiver.connect()

        nodes_data = receiver.scan_entities_boundingboxes()
        if not nodes_data:
            print("No entities found in the scan area.")
        else:
            print(f"Found {len(nodes_data)} entities, calculating edges...")
            # Exactly the env's edge logic (it scans the bounding boxes once more itself)
            edges_data = Edging.translateEntitesToEdges(receiver, supply=cfg.SUPPLY) or []
            create_factorio_graphml(nodes_data, edges_data, 'yED_Factory.graphml')

    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        receiver.disconnect()
        print("RCON disconnected.")
