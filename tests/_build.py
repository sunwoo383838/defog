import os
import sys
import warnings

warnings.filterwarnings("ignore")


def setup_path(root):
    for p in (os.path.join(root, "src"), root):
        if p not in sys.path:
            sys.path.insert(0, p)


TINY = [
    "model.n_layers=2",
    "model.hidden_mlp_dims={X:32,E:16,y:32}",
    "model.hidden_dims={dx:32,de:16,dy:16,n_head:4,dim_ffX:32,dim_ffE:16,dim_ffy:32}",
    "general.wandb=disabled",
    "train.batch_size=4",
]


def build(root, dataset, overrides=()):
    setup_path(root)
    import graph_tool
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=os.path.join(root, "configs"), version_base="1.3"):
        cfg = compose(
            config_name="config",
            overrides=[f"+experiment={dataset}", f"dataset={dataset}"] + TINY + list(overrides),
        )

    from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
    from graph_discrete_flow_model import GraphDiscreteFlowModel
    from models.extra_features import DummyExtraFeatures, ExtraFeatures
    from analysis.visualization import NonMolecularVisualization
    from datasets.spectre_dataset import SpectreGraphDataModule, SpectreDatasetInfos
    from analysis.spectre_utils import PlanarSamplingMetrics, SBMSamplingMetrics

    datamodule = SpectreGraphDataModule(cfg)
    sampling_metrics = (SBMSamplingMetrics if dataset == "sbm" else PlanarSamplingMetrics)(datamodule)
    dataset_infos = SpectreDatasetInfos(datamodule, cfg.dataset)
    extra_features = (ExtraFeatures(cfg.model.extra_features, cfg.model.rrwp_steps, dataset_info=dataset_infos)
                      if cfg.model.extra_features is not None else DummyExtraFeatures())
    domain_features = DummyExtraFeatures()
    dataset_infos.compute_input_output_dims(
        datamodule=datamodule, extra_features=extra_features, domain_features=domain_features
    )
    dataset_infos.compute_reference_metrics(datamodule=datamodule, sampling_metrics=sampling_metrics)

    import pytorch_lightning as pl

    pl.seed_everything(cfg.train.seed, workers=False)
    model = GraphDiscreteFlowModel(
        cfg=cfg,
        dataset_infos=dataset_infos,
        train_metrics=TrainAbstractMetricsDiscrete(),
        sampling_metrics=sampling_metrics,
        visualization_tools=NonMolecularVisualization(dataset_name=cfg.dataset.name),
        extra_features=extra_features,
        domain_features=domain_features,
        test_labels=None,
    )
    return cfg, datamodule, model


def first_batches(datamodule, k=2):
    out = []
    for i, b in enumerate(datamodule.test_dataloader()):
        if i >= k:
            break
        out.append(b)
    return out


def dense(batch):
    from src import utils

    dense_data, node_mask = utils.to_dense(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    dense_data = dense_data.mask(node_mask)
    return dense_data.X, dense_data.E, batch.y, node_mask
