"""Rebuild pre-reset contacts from small stand-in buffers, without importing MjLab."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from steering_contact import _snapshot


def array(values):
    data = np.asarray(values)
    return NS(numpy=lambda: data)


def mock_env():
    # Two genuine robot pairs, one ground, one other world, one sensor-only,
    # one inactive buffer slot. The first robot pair has two contact points.
    data = NS(nacon=array([6]), naconmax=7, overflow=array([0]),
              contact=NS(worldid=array([0, 0, 0, 1, 0, 0, 0]), type=array([1, 3, 1, 1, 2, 1, 1]),
                         geom=array([[0, 1], [1, 2], [2, 1], [1, 2], [3, 2], [3, 1], [3, 1]]),
                         dist=array([0, -.01, -.01, 0, 0, .0001, 0]), includemargin=array([.001]*7)))
    body_names = ["world", "terrain", "robot/LINK_BASE", "robot/A", "robot/B", "robot/C"]
    model = NS(ngeom=4, geom_bodyid=[1, 3, 4, 5], body_parentid=[0, 0, 0, 2, 3, 2],
               body=lambda b: NS(id=body_names.index(b)) if isinstance(b, str) else NS(name=body_names[b]),
               geom=lambda g: NS(name=["floor", "", "g2", "g3"][g]), sensor=lambda name: NS(id=0),
               sensor_objid=[2], sensor_refid=[2])
    subtree = NS(entity="robot", mode="subtree", pattern="LINK_BASE")
    contact = NS(cfg=NS(name="self_collision", fields=("found",), reduce="none", num_slots=1,
                        secondary_policy="first", primary=subtree, secondary=subtree),
                 data=NS(found=np.array([[3.]]), force_history=None))
    flags = {"time_out": np.array([False]), "self_collision": np.array([True]),
             "base_too_low": np.array([False])}
    configs = {"self_collision": NS(func=NS(__name__="illegal_contact"), params={"sensor_name": "self_collision"}),
               "base_too_low": NS(params={"minimum_height": .72})}
    terms = NS(active_terms=list(flags), get_term=flags.get, get_term_cfg=configs.get)
    return NS(sim=NS(wp_data=data, mj_model=model), scene={"self_collision": contact},
              episode_length_buf=np.array([59]), termination_manager=terms)


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.env = mock_env()

    def capture(self):
        return _snapshot(self.env)

    def test_contact_fields_and_data_lifetime(self):
        saved = self.capture()
        self.assertEqual(saved["step"], 58)
        self.assertEqual(saved["terms"], ["self_collision"])
        self.assertEqual(saved["status"], "matched")
        self.assertEqual(saved["found"], 3)
        self.assertIsNone(saved["force_threshold_n"])
        self.assertEqual([c["index"] for c in saved["contacts"]], [1, 2, 5])
        self.assertEqual(saved["contacts"][0]["geom_names"], [None, "g2"])
        self.assertEqual(saved["contacts"][2]["body_names"], ["robot/C", "robot/A"])
        self.assertEqual(saved["contacts"][2]["distance_m"], .0001)
        self.env.sim.wp_data.contact.geom.numpy()[:] = 0
        self.assertEqual(saved["contacts"][0]["geom_ids"], [1, 2])
        json.dumps(saved, allow_nan=False)

    def test_non_collision_does_not_read_contacts(self):
        self.env.termination_manager.get_term("self_collision")[0] = False
        self.env.sim = None
        self.assertIsNone(self.capture())

    def test_cross_check_count(self):
        self.env.scene["self_collision"].data.found[0, 0] = 2
        result = self.capture()
        self.assertEqual((result["status"], result["contacts"]), ("count_mismatch", []))

    def test_flex_or_invalid_geom_cannot_alias_last_geom(self):
        self.env.sim.wp_data.contact.geom.numpy()[1, 0] = -1
        self.assertEqual(self.capture()["status"], "invalid_geom")

    def test_capacity(self):
        self.env.sim.wp_data.nacon = array([8])
        self.assertEqual(self.capture()["status"], "overflow")

    def test_incompatible_sensor_is_not_explained(self):
        self.env.scene["self_collision"].cfg.reduce = "netforce"
        self.assertEqual(self.capture()["status"], "unexpected_sensor")
