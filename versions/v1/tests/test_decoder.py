from argparse import Namespace
from io import StringIO
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch.nn import functional as F

from qaia.checkpoint import save_model, load_model, export_parameters
from qaia.data import load_case, read_text_case
from tests.fixtures import demo_case
from qaia.graph import Checks
from qaia.inference import predictions
from qaia.model import UnfoldedDSB, UnfoldedCIM
from qaia.ops import ParityField
from qaia.runtime import PreparedCase
from tests import reference


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(7)
        self.rng = np.random.default_rng(7)

    def test_parity_forward_and_backward(self):
        H = np.array([[1,1,0,1,0], [0,1,1,0,0], [0,0,0,0,1], [0,0,0,0,0]], dtype=np.uint8)
        old_graph, graph = reference.Checks(H).double(), Checks(H).double()
        spins = torch.where(torch.randn(4,5)>0, 1., -1.).double().requires_grad_()
        upstream = torch.randn_like(spins)
        expected, actual = old_graph.field(spins), graph.field(spins)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        expected_grad = torch.autograd.grad(expected, spins, upstream)[0]
        actual_grad = torch.autograd.grad(actual, spins, upstream)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)
        graph.eval()
        with torch.inference_mode():
            torch.testing.assert_close(graph.field(spins), expected, rtol=0, atol=0)

    def test_exact_parity_gradient_with_finite_differences(self):
        H = np.array([[1,1,1,0], [0,1,0,1]], dtype=np.uint8)
        graph = Checks(H).double()
        spins = (1+.1*torch.randn(2,4, dtype=torch.float64)).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(
            lambda s: ParityField.apply(s, graph.neighbors, graph.mask),
            (spins,), eps=1e-6, atol=1e-5, rtol=1e-4))

    def test_full_model_matches_reference_values_and_gradients(self):
        for n, k in ((24,12), (648,324)):
            case = demo_case(n,k,4,self.rng)
            llr = torch.from_numpy(case.llr)
            target = torch.from_numpy(case.bits[:,:k]).float()
            old, new = reference.UnfoldedDSB(), UnfoldedDSB()
            new.load_state_dict(old.state_dict())
            x_old = old(llr, reference.Checks(case.H))
            x_new = new(llr, Checks(case.H))
            torch.testing.assert_close(x_new,x_old,rtol=0,atol=0)
            F.binary_cross_entropy_with_logits(-4*x_old[:,:k],target).backward()
            F.binary_cross_entropy_with_logits(-4*x_new[:,:k],target).backward()
            for (name,a),(_,b) in zip(old.named_parameters(),new.named_parameters()):
                self.assertTrue(torch.isfinite(b.grad).all(),name)
                torch.testing.assert_close(b.grad,a.grad,rtol=5e-4,atol=2e-6,msg=name)
            old.eval(); new.eval()
            with torch.inference_mode():
                torch.testing.assert_close(new(llr,Checks(case.H)),
                    old(llr,reference.Checks(case.H)),rtol=0,atol=0)

    def test_all_twelve_noiseless_shapes_and_batch_chunking(self):
        model = UnfoldedDSB().eval()
        device = torch.device("cpu")
        for n in (648,1296,1944,3888):
            for numerator,denominator in ((1,2),(2,3),(3,4)):
                k = n*numerator//denominator
                case = demo_case(n,k,1,self.rng)
                case.llr = 8*(1-2*case.bits.astype(np.float32))
                prepared = PreparedCase.make(case,device)
                np.testing.assert_array_equal(predictions(model,prepared,device),case.bits)
        case = demo_case(64,32,17,self.rng)
        prepared = PreparedCase.make(case,device)
        np.testing.assert_array_equal(predictions(model,prepared,device,1),
                                      predictions(model,prepared,device,16))

    def test_checkpoint_backward_compatibility_and_export(self):
        import json
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"decoder.pt"
            old = reference.UnfoldedDSB()
            torch.save({"format_version":1,"steps":50,"validation_score":0.,
                        "state_dict":old.state_dict()},path)
            new = load_model(path,torch.device("cpu"))
            self.assertEqual(new.steps,50)
            save_model(new,path,1.)
            exported = Path(folder)/"parameters.json"
            export_parameters(Namespace(model=str(path),out=str(exported)))
            data = json.loads(exported.read_text())
            self.assertEqual(len(data["dt"]),50)
            self.assertLess(exported.stat().st_size,512*1024)

    def test_official_text_and_label_isolation(self):
        a = np.ones((7,7),dtype=np.uint8)-np.eye(7,dtype=np.uint8)
        H = np.concatenate((a,np.eye(7,dtype=np.uint8)),axis=1)
        G = np.concatenate((np.eye(7,dtype=np.uint8),a.T),axis=1)
        bits = np.array([[1]*7+[0]*7],dtype=np.uint8)
        text = StringIO()
        text.write("14 7 1 6.0\n")
        np.savetxt(text,H,fmt="%d")
        np.savetxt(text,1-2*bits.astype(np.float32),fmt="%.1f")
        np.savetxt(text,G,fmt="%d")
        read_text_case(StringIO(text.getvalue()),"test")
        with tempfile.TemporaryDirectory() as folder:
            inp = Path(folder)/"publish.in"
            inp.write_text(text.getvalue())
            answer = inp.with_suffix(".ans")
            np.savetxt(answer,bits,fmt="%d")
            self.assertIsNone(load_case(inp,labels=False).bits)
            np.testing.assert_array_equal(load_case(inp,labels=True).bits,bits)
            official = inp.with_suffix(".a")
            np.savetxt(official,bits,fmt="%d")
            answer.write_text("local predictions are not labels")
            np.testing.assert_array_equal(load_case(inp,labels=True).bits,bits)
            official.write_text("1 0")
            with self.assertRaises(ValueError):
                load_case(inp,labels=True)
            np.savetxt(official,bits,fmt="%d")
            answer.write_text("invalid answer file")
            self.assertIsNone(load_case(inp,labels=False).bits)
            np.testing.assert_array_equal(load_case(inp,labels=True).bits,bits)

    def test_steps_are_capped(self):
        for steps in (0,51):
            with self.assertRaises(ValueError):
                UnfoldedDSB(steps)
            with self.assertRaises(ValueError):
                UnfoldedCIM(steps)

    def test_simcim_gradient_and_six_start_checkpoint(self):
        case = demo_case(32,16,3,self.rng)
        model = UnfoldedCIM(4)
        graph = Checks(case.H)
        out = model(torch.from_numpy(case.llr), graph)
        F.binary_cross_entropy_with_logits(
            -4*out[:,:case.k], torch.from_numpy(case.bits[:,:case.k]).float()
        ).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        model.restarts = 6
        model.eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'cim.pt'
            save_model(model,path,1.)
            loaded = load_model(path,torch.device('cpu'))
            self.assertEqual(loaded.restarts,6)
            with torch.inference_mode():
                torch.testing.assert_close(model(torch.from_numpy(case.llr),graph),
                                           loaded(torch.from_numpy(case.llr),graph),rtol=0,atol=0)


if __name__ == "__main__":
    unittest.main()
