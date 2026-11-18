import unittest
import numpy as np
from motion_completion import upright_mirror_settled

class CompletionTests(unittest.TestCase):
    def test_measured_upright_mirror_endpoint(self):
        # Actual trace from the complete run: arm within .053 degrees,
        # gripper linkage residual 2.601 degrees, TCP .534mm/.094 degrees.
        self.assertTrue(upright_mirror_settled(np.radians(.053),np.radians(2.601),.000534,np.radians(.094),.7-np.radians(1.427)))

    def test_inaccurate_or_open_endpoints_rejected(self):
        good=[np.radians(.053),np.radians(2.601),.000534,np.radians(.094),.7-np.radians(1.427)]
        for index,value in ((0,.016),(1,np.radians(3.1)),(2,.0011),(3,np.radians(.6)),(4,.64),(4,float('nan'))):
            with self.subTest(index=index,value=value):
                case=good.copy();case[index]=value
                self.assertFalse(upright_mirror_settled(*case))

if __name__=='__main__':unittest.main()
