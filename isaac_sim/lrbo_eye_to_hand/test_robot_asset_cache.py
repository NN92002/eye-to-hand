import tempfile
import unittest
from pathlib import Path
from robot_asset_cache import robot_inputs

class AssetCacheTests(unittest.TestCase):
    def test_robot_and_mesh_edits_invalidate_signature(self):
        with tempfile.TemporaryDirectory() as folder:
            mesh=Path(folder)/'link.stl';mesh.write_bytes(b'original')
            urdf=f'<robot><mesh filename="{mesh}"/></robot>'
            a,_=robot_inputs(urdf)
            self.assertEqual(a,robot_inputs(urdf)[0])
            self.assertNotEqual(a,robot_inputs(urdf.replace('<robot>','<robot name="new">'))[0])
            mesh.write_bytes(b'changed mesh contents')
            self.assertNotEqual(a,robot_inputs(urdf)[0])

if __name__=='__main__':unittest.main()
