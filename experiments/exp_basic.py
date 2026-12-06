import os
import torch
from model import SFMamba_NG_pscan_inverted, Transformer, Informer, Reformer, Flowformer, Flashformer, \
    iTransformer, iInformer, iReformer, iFlowformer, iFlashformer, DLinear, PathFormer, PULSE, TimeXer, XLinear, PatchMLP
from model import PatchTST as PatchTSTModule
from model import TimesNet as TimesNetModule
            #, timesfm
from model.CAC_net_ablation import CAC_net, CAC_net_without_VarProjector, CAC_net_without_VarInteraction, CAC_net_DirectedMoE
import model.CACNetFreq as CACNetFreq
import model.CACNetPeriod as CACNetPeriod
import model.CACNetTrend as CACNetTrend
import model.CACNetTrendFiLM as CACNetTrendFiLM
import model.CACNetStandard as CACNetStandard
import model.CACNetFull as CACNetFull
import model.CACNetIDec as CACNetIDec
import model.CACNetDirected as CACNetDirected
import model.CACNetDirectedFull as CACNetDirectedFull
import model.CACNetDirectedReplace as CACNetDirectedReplace
import model.CACNetPatch as CACNetPatch
import model.CACNetMask as CACNetMask
import model.CACNetDiGateV2 as CACNetDiGateV2
import model.CACNetMixer as CACNetMixer
import model.CACNetHybrid as CACNetHybrid
import model.CACNetSparse as CACNetSparse
import model.CACNetDelay as CACNetDelay
import model.CACNetCondGate as CACNetCondGate
import model.CACNetDualPath as CACNetDualPath
import model.CACNetMoE as CACNetMoE
import model.CACNetMoEDirected as CACNetMoEDirected
import model.CACNetSepHead as CACNetSepHead
import model.CACNetAug as CACNetAug
import model.CACNetPhys as CACNetPhys
import model.CACNetCondGateV2 as CACNetCondGateV2
import model.CACNetNoTrend as CACNetNoTrend
import model.CACNetNoBeta as CACNetNoBeta
import model.CACNetCondGateNoHead as CACNetCondGateNoHead
import model.CACNetTimeStepEmbed as CACNetTimeStepEmbed
import model.CACNetBiGate as CACNetBiGate


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'SFMamba_NG_pscan_inverted': SFMamba_NG_pscan_inverted,
            'Transformer': Transformer,
            'Informer': Informer,
            'Reformer': Reformer,
            'Flowformer': Flowformer,
            'Flashformer': Flashformer,
            'iTransformer': iTransformer,
            'iInformer': iInformer,
            'iReformer': iReformer,
            'iFlowformer': iFlowformer,
            'iFlashformer': iFlashformer,
            'DLinear': DLinear,
            'PathFormer':PathFormer,
            'CAC_net_without_VarProjector': CAC_net_without_VarProjector,
            'CAC_net_without_VarInteraction': CAC_net_without_VarInteraction,
            'CAC_net': CAC_net,
            'CAC_net_DirectedMoE': CAC_net_DirectedMoE,
            'PULSE': PULSE,
            'TimeXer': TimeXer,
            'XLinear': XLinear,
            'PatchMLP': PatchMLP,
            'PatchTST': PatchTSTModule,
            'TimesNet': TimesNetModule,
            'CACNetFreq': CACNetFreq,
            'CACNetPeriod': CACNetPeriod,
            'CACNetTrend': CACNetTrend,
            'CACNetTrendFiLM': CACNetTrendFiLM,
            'CACNetStandard': CACNetStandard,
            'CACNetFull': CACNetFull,
            'CACNetIDec': CACNetIDec,
            'CACNetDirected': CACNetDirected,
            'CACNetDirectedFull': CACNetDirectedFull,
            'CACNetDirectedReplace': CACNetDirectedReplace,
            'CACNetPatch': CACNetPatch,
            'CACNetMask': CACNetMask,
            'CACNetDiGateV2': CACNetDiGateV2,
            'CACNetMixer': CACNetMixer,
            'CACNetHybrid': CACNetHybrid,
            'CACNetSparse': CACNetSparse,
            'CACNetDelay': CACNetDelay,
            'CACNetCondGate': CACNetCondGate,
            'CACNetDualPath': CACNetDualPath,
            'CACNetMoE': CACNetMoE,
            'CACNetMoEDirected': CACNetMoEDirected,
            'CACNetSepHead': CACNetSepHead,
            'CACNetAug': CACNetAug,
            'CACNetPhys': CACNetPhys,
            'CACNetCondGateV2': CACNetCondGateV2,
            'CACNetNoTrend': CACNetNoTrend,
            'CACNetNoBeta': CACNetNoBeta,
            'CACNetCondGateNoHead': CACNetCondGateNoHead,
            'CACNetTimeStepEmbed': CACNetTimeStepEmbed,
            'CACNetBiGate': CACNetBiGate,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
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
