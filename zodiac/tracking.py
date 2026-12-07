"""Optional scalar-only experiment sharing. Local training remains authoritative."""
import os
import warnings
from pathlib import Path

from .common import PROJECT_ROOT, write_json

PUBLIC_CONFIG_KEYS = (
    "model", "pretrained", "epochs", "batch_size", "learning_rate", "optimizer",
    "momentum", "weight_decay", "augmentation", "image_size", "seed", "device",
)


class ExperimentTracker:
    def __init__(self, options, config, output):
        self.options = options or {}
        self.config = {key: config[key] for key in PUBLIC_CONFIG_KEYS if key in config}
        self.output = Path(output)
        self.run = None
        self.failed = False
        self.status = {"enabled":bool(options), "mode":self.options.get("mode", "online")}

    def _save(self):
        write_json(self.output / "tracking.json", self.status)

    def __enter__(self):
        if not self.options:
            return self
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("Install requirements-tracking.txt before enabling W&B") from exc
        mode = self.options.get("mode", "online")
        if mode not in ("online", "offline"):
            raise ValueError("W&B mode must be online or offline")
        # Do not cause an unexpected sign-in prompt halfway through starting training.
        if mode == "online" and not wandb.api.api_key:
            raise RuntimeError("W&B not logged in. Run: python -m wandb login; never paste API keys into Git or chat")
        cache = PROJECT_ROOT / ".cache" / "wandb"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("WANDB_CACHE_DIR", str(cache / "cache"))
        os.environ.setdefault("WANDB_CONFIG_DIR", str(cache / "config"))
        try:
            self.run = wandb.init(
                project=self.options.get("project", "chinese-zodiac-classification"),
                entity=self.options.get("entity") or None,
                name=self.options.get("name") or self.output.name,
                dir=str(cache), mode=mode, config=self.config,
                settings=wandb.Settings(console="off", disable_git=True, save_code=False,
                                        x_disable_stats=True, x_disable_meta=True,
                                        init_timeout=30),
            )
            self.run.define_metric("epoch")
            self.run.define_metric("epoch/*", step_metric="epoch")
            self.run.define_metric("batch/global_step")
            self.run.define_metric("batch/*", step_metric="batch/global_step")
            self.status.update(run_id=self.run.id, url=self.run.url if mode == "online" else None,
                               local_dir=self.run.dir, state="running")
            self._save()
            if mode == "online":
                print(f"Team training dashboard: {self.run.url}", flush=True)
            else:
                print(f"Offline tracking: {self.run.dir}; teammates cannot view it until synced", flush=True)
        except Exception:
            if self.run is not None:
                try:
                    self.run.finish(exit_code=1)
                except Exception:
                    pass
            raise
        return self

    def log(self, values):
        if self.run is None or self.failed:
            return
        try:
            self.run.log(values)
        except Exception as exc:
            self.failed = True
            self.status.update(state="sync_error", error_type=type(exc).__name__)
            self._save()
            warnings.warn("Cloud logging failed; local training and history.csv continue. Check tracking.json and sync logs later.")

    def summary(self, values):
        if self.run is None or self.failed:
            return
        try:
            self.run.summary.update(values)
        except Exception as exc:
            self.failed = True
            self.status.update(state="sync_error", error_type=type(exc).__name__)
            self._save()
            warnings.warn("Cloud summary failed; local metadata.json remains available.")

    def __exit__(self, exc_type, exc, tb):
        if self.run is not None:
            try:
                self.run.finish(exit_code=1 if exc_type else 0)
                if not self.failed:
                    self.status["state"] = "failed" if exc_type else "finished"
            except Exception as finish_error:
                self.status.update(state="sync_error", error_type=type(finish_error).__name__)
                warnings.warn("Could not finish cloud sync; local files are preserved.")
            self._save()
        return False


class SwanLabTracker(ExperimentTracker):
    """Use the pinned SwanLab 0.10 API, without collecting media or machine metadata."""
    def __enter__(self):
        if not self.options:
            return self
        cache = PROJECT_ROOT / ".cache" / "swanlab"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("SWANLAB_ROOT", str(cache))
        try:
            import swanlab
        except ImportError as exc:
            raise RuntimeError("Install requirements-swanlab.txt before enabling SwanLab") from exc
        mode = self.options.get("mode", "online")
        if mode not in ("online", "offline"):
            raise ValueError("SwanLab mode must be online or offline")
        settings = swanlab.Settings(
            interactive=False, on_online_error="raise",
            probe=swanlab.Settings.Probe(hardware=False, runtime=False, requirements=False,
                                        conda=False, git=False, swanlab=False, monitor=False),
            terminal=swanlab.Settings.Terminal(proxy_type="none"),
        )
        if mode == "online" and not settings.api_key:
            raise RuntimeError("SwanLab not logged in. Run scripts/swanlab_login.ps1 first; never share the API key")
        self.result_summary = {}
        try:
            self.run = swanlab.init(
                project=self.options.get("project", "chinese-zodiac-classification"),
                workspace=self.options.get("entity") or None,
                name=self.options.get("name") or self.output.name,
                log_dir=str(cache / "runs"), mode=mode, on_online_error="raise",
                public=False, config=self.config, settings=settings,
            )
            self.status.update(provider="swanlab", run_id=self.run.id,
                               url=self.run.url if mode == "online" else None,
                               local_dir=str(self.run.dir), state="running")
            self._save()
            if mode == "online":
                print(f"Team training dashboard: {self.run.url}", flush=True)
            else:
                print(f"Offline SwanLab tracking: {self.run.dir}; no cloud upload", flush=True)
        except Exception:
            if self.run is not None:
                try:
                    self.run.finish(state="crashed", error="Experiment initialization failed")
                except Exception:
                    pass
            raise
        return self

    def log(self, values):
        if self.run is None or self.failed:
            return
        try:
            # SwanLab supports per-metric step counts; epoch and batch use distinct series.
            step = int(values.get("batch/global_step", values.get("epoch", 0)))
            self.run.log(values, step=step)
        except Exception as exc:
            self.failed = True
            self.status.update(state="sync_error", error_type=type(exc).__name__)
            self._save()
            warnings.warn("SwanLab logging failed; local training and history.csv continue.")

    def summary(self, values):
        if self.run is None or self.failed:
            return
        try:
            self.result_summary.update(values)
            self.run.config.update({"result_summary":dict(self.result_summary)})
        except Exception as exc:
            self.failed = True
            self.status.update(state="sync_error", error_type=type(exc).__name__)
            self._save()
            warnings.warn("SwanLab summary failed; local metadata.json remains available.")

    def __exit__(self, exc_type, exc, tb):
        if self.run is not None:
            try:
                self.run.finish(state="crashed" if exc_type else "success",
                                error="Training failed; see local logs" if exc_type else None)
                if not self.failed:
                    self.status["state"] = "failed" if exc_type else "finished"
            except Exception as finish_error:
                self.status.update(state="sync_error", error_type=type(finish_error).__name__)
                warnings.warn("Could not finish SwanLab sync; local files are preserved.")
            self._save()
        return False


def create_tracker(options, config, output):
    provider = (options or {}).get("provider", "wandb")
    if provider == "swanlab":
        return SwanLabTracker(options, config, output)
    if provider == "wandb":
        return ExperimentTracker(options, config, output)
    raise ValueError("Tracking provider must be wandb or swanlab")
