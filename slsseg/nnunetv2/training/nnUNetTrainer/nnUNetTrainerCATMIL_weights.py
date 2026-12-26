"""CATMIL with other loss weights (Appendix E, sensitivity to lambda_CAT and lambda_MIL).

Named CATMIL_CAT0xMIL0y for lambda_cat = 0.x and lambda_mil = 0.y. CAT01MIL02 equals the
configuration of the main experiments (nnUNetTrainerCATMIL); it has its own name so that a
fold_all run does not mix with the cross-validation models in the same results folder.
"""
from comploss.integrations.nnunet import nnUNetTrainerCATMIL


class nnUNetTrainerCATMIL_CAT01MIL01(nnUNetTrainerCATMIL):
    loss_lambda_cat = 0.1
    loss_lambda_mil = 0.1


class nnUNetTrainerCATMIL_CAT01MIL02(nnUNetTrainerCATMIL):
    loss_lambda_cat = 0.1
    loss_lambda_mil = 0.2


class nnUNetTrainerCATMIL_CAT02MIL01(nnUNetTrainerCATMIL):
    loss_lambda_cat = 0.2
    loss_lambda_mil = 0.1


class nnUNetTrainerCATMIL_CAT02MIL02(nnUNetTrainerCATMIL):
    loss_lambda_cat = 0.2
    loss_lambda_mil = 0.2
