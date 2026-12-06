import os
import torch
from model import SFMamba_NG_pscan_inverted


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'SFMamba_NG_pscan_inverted': SFMamba_NG_pscan_inverted,
            #'iTransformer': iTransformer,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            gpu_id = int(self.args.gpu)
            if gpu_id >= torch.cuda.device_count():
                gpu_id = 0
            device = torch.device(f'cuda:{gpu_id}')
            print(f'Use GPU: cuda:{gpu_id}')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
