from xml.etree import ElementTree

from osimpy.utils import rebase_model_geometry


def test_scaled_model_retains_assets_from_both_native_source_search_locations(tmp_path):
    source = tmp_path / "source"
    geometry = source / "Geometry"
    geometry.mkdir(parents=True)
    direct = source / "ground.stl"
    nested = geometry / "bone.stl"
    direct.write_bytes(b"source ground asset")
    nested.write_bytes(b"source bone asset")
    output = tmp_path / "results"
    output.mkdir()
    scaled = output / "scaled.osim"
    scaled.write_text(
        '<OpenSimDocument><Model><Mesh><mesh_file>ground.stl</mesh_file>'
        '<scale_factors>1 2 3</scale_factors></Mesh><Mesh><mesh_file>bone.stl</mesh_file>'
        '</Mesh><Mesh><mesh_file>unresolved.stl</mesh_file></Mesh></Model></OpenSimDocument>'
    )
    rebase_model_geometry(source / "generic.osim", scaled)
    tree = ElementTree.parse(scaled)
    references = [element.text for element in tree.findall(".//mesh_file")]
    assert references == [str(direct.resolve()), str(nested.resolve()), "unresolved.stl"]
    assert tree.find(".//scale_factors").text == "1 2 3"
    assert direct.read_bytes() == b"source ground asset"
    assert nested.read_bytes() == b"source bone asset"
