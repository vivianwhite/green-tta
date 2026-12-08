## **Green TTA: Benchmarking the Energy Consumption of Test-Time Adaptation** 

We systematically benchmark the energy-accuracy trade-offs of eight TTA methods (BN, Tent, ETA, EATA, SAR, LAME, L-TTA, and FOA) on six architectures (ResNet-50, ViT-B, ViT-S, EfficientNet, and two MobileNet-v4 variants) under ImageNet-C corruptions. We use CodeCarbon to measure the total energy cost during adaptation, and Zeus for a fine-grained GPU energy breakdown. Finally, we explore an energy-bounded evaluation using the Zeus results, inspired by [Alfarra et al. 2024](https://proceedings.mlr.press/v235/alfarra24a.html).

### Setup instructions
#### Environment
* Clone the repository to your local directory and `cd green-tta`
* Make virtual environment: `python -m venv .venv`
* Activate: `source .venv/bin/activate` 
* Install requirements: `pip install -r requirements.txt`

#### L-TTA
For L-TTA, we use warmed-up stem layer weights from the original implementation. 
* From root (`green-tta/`): `mkdir .ckpts`
* `curl -L "https://zenodo.org/records/13917882/files/ResNet50.zip?download=1" -o ./.ckpts/ResNet50.zip`
* `unzip -q ./.ckpts/ResNet50.zip -d ./.ckpts/ResNet50`
* `rm ./.ckpts/ResNet50.zip`

#### Data
* ImageNet-C can be downloaded from [https://zenodo.org/records/2235448](https://zenodo.org/records/2235448). 
* ImageNet (clean) is needed for EATA's Fisher matrices (2,000 training images), for FOA source domain statistics, and to generate corrupted training subsets for the
fine-tuning oracles. ImageNet requires registration and
agreement to its terms at [https://image-net.org/download-images](https://image-net.org/download-images).
* Pass the dataset paths with `--imagenet_c /path/to/ImageNet-C` and `--imagenet /path/to/ImageNet` or set as environment variables; see `.env.example`.


## Running experiments
* `bash scripts/run_benchmark.sh` will run the full benchmark over 3 seeds on ImageNet-C in both the episodic and continual settings. Results averaged across corruptions are saved to `results/benchmark/episodic_agg_log.csv` and `results/benchmark/continual_agg_log.csv`. We have included ours in `reference_results/` for reproducibility.
* `bash scripts/run_zeus.sh` will run the Zeus analysis on the Gaussian noise corruption of ImageNet-C, averaged over 3 seeds. Results are saved to `results/zeus/gaussian_noise_lvl_5.csv`. We have included ours in `reference_results/` for reproducibility.  
* `bash scripts/run_energy_bound.sh` will run the energy-bounded experiments over 3 seeds on ImageNet-C in the episodic setting. Results are saved to `results/energy_bounded.csv`. NOTE: requires the Zeus results file (`results/zeus/gaussian_noise_lvl_5.csv`), which we have included in `reference_results/`. Run with `--reference` to load our Zeus results file.

| Example command | Expected result* |
|---|---|
| `python benchmark.py --setting episodic --model resnet50 --method tent --seed 1 --imagenet_c $YOUR_PATH` | 35.8% accuracy, 5 Wh | 
| `python benchmark.py --setting episodic --model resnet50 --method eata --seed 1 --imagenet_c $YOUR_PATH --imagenet $YOUR_PATH` | 38.9% accuracy, 5.3 Wh | 
| `python profile_zeus.py --model resnet50 --method tent --seed 1 --imagenet_c $YOUR_PATH` | 15.58% accuracy (Gaussian noise), 7647 J |
| `python energy_bounded.py --model resnet50 --method tent --seed 1 --beta 2.0 --imagenet_c $YOUR_PATH` | 34.71% accuracy, 1.93x energy overhead compared to standard inference |

*Energy computed on RTX 5090 GPU; results will differ on other hardware. See Tables 1, 11, and 12 for the variance we observed over 3 seeds.

## Plotting results
* `python plots/plot_fig1_overhead.py` generates `plots/fig1_overhead.png`
* `python plots/plot_fig2_openalex.py` generates `plots/fig2_openalex.png` and requires `results/openalex/counts_by_year.csv`
* `python plots/plot_fig3_resnet_vit.py` requires `results/benchmark/episodic_agg_log.csv` and `results/benchmark/continual_agg_log.csv` to generate `plots/fig3_resnet_vit.png`
* `python plots/plot_fig4_archs.py` generates `plots/fig4_archs.png`. Note: we hand-select and hardcode the optimal TTA method to plot per architecture.
* `python plots/plot_fig5_zeus.py` requires `results/zeus/gaussian_noise_lvl_5.csv` to generate `plots/fig5a_resnet_zeus.png` and `plots/fig5b_vit_zeus.png`
* `python plots/plot_fig6_bounds.py` requires `results/energy_bounded.csv` to generate `plots/fig6_bounds.png`
  
Pass `--reference` with any plotting command to recreate paper figures using reference results.
  
## Extending the benchmark
### Add a method
* `git subtree add --prefix=methods/<method name> <URL_TO_METHOD_REPO> main --squash`
* edit `methods/__init__.py` to cleanly import the method
* import the method and edit `setup_tta()` function in `utils/tta.py` to run the new method

###  Add a model
* edit `load_base_model()` function in `utils/misc.py` to load the new architecture

### Updating TTA + energy paper counts
* running `python run_openalex.py` will generate new outputs from OpenAlex, which is continuously updated. Results will differ from ours, which were queried on October 26, 2026. We manually screened the returned TTA + energy paper list to find papers that include energy measurements in their results. We hope that the number of TTA papers measuring energy continues to scale upward! :chart_with_upwards_trend:

## Contributing

The Hammer Lab at UBC believes in open-source and DIY AI! We welcome suggestions, bug reports, and contributions. Please open an
[issue](../../issues) to report a problem or propose a change, or send a pull request. If you add a new method or model, it would be much appreciated to include a short smoke-test command showing it runs.

## Contact
Reach out to vivwhite@cs.ubc.ca (code maintainer) with any comments or questions. 
