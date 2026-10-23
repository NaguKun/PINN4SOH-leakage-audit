#!/bin/bash
# Upload code+data as a private Kaggle dataset and push benchmark kernels (run from the repository root).
#   bash kaggle/push.sh dataset          # create the dataset (first time)
#   bash kaggle/push.sh update           # new dataset version after code changes
#   bash kaggle/push.sh kernel <slug> "<python list of run_benchmark.py args>"
# e.g. bash kaggle/push.sh kernel pinn4soh-bench-mlp "['--models', 'mlp']"
#      bash kaggle/push.sh kernel-gpu pinn4soh-pcdvn "[['--pool', 'all', '--onehot', '--out', 'results/pcdvn_pool']]"
# Results: kaggle kernels output natsukiseba/<slug> -p <dir>  (benchmark_results.zip, benchmark_logs.zip)
set -e
KAGGLE=${KAGGLE:-~/Library/Python/3.9/bin/kaggle}
USER_NAME=natsukiseba
STAGE=/tmp/kaggle_pinn

stage_dataset() {
  rm -rf $STAGE/dataset && mkdir -p $STAGE/dataset
  rsync -a --exclude .venv --exclude .git --exclude .omc --exclude results --exclude __pycache__ \
        --exclude .DS_Store --exclude 'results analysis/processed results*' --exclude '*.png' \
        --exclude kaggle --exclude benchmark_logs --exclude rawdata --exclude 'paper/mentor_*' ./ $STAGE/dataset/code/
  # Kaggle fails to process this zip if it is uploaded as .zip, so it is renamed to .bin
  (cd $STAGE/dataset && zip -qr pinn4soh.zip code && rm -rf code && mv pinn4soh.zip pinn4soh.bin)
  echo "{\"title\": \"pinn4soh-code\", \"id\": \"$USER_NAME/pinn4soh-code\", \"licenses\": [{\"name\": \"CC0-1.0\"}]}" \
    > $STAGE/dataset/dataset-metadata.json
}

case $1 in
  dataset) stage_dataset; $KAGGLE datasets create -p $STAGE/dataset ;;
  update)  stage_dataset; $KAGGLE datasets version -p $STAGE/dataset -m "update" ;;
  kernel)
    d=$STAGE/$2; mkdir -p $d
    sed "s|__BENCH_ARGS__|$3|" kaggle/kernel_template.py > $d/run.py
    cat > $d/kernel-metadata.json <<EOM
{"id": "$USER_NAME/$2", "title": "$2", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": false, "enable_internet": false,
 "dataset_sources": ["$USER_NAME/pinn4soh-code"], "competition_sources": [], "kernel_sources": []}
EOM
    $KAGGLE kernels push -p $d ;;
  kernel-bench-gpu)
    # bash kaggle/push.sh kernel-bench-gpu <slug> "<python list of run_benchmark.py args>"   (e.g. PIKAN on 2x T4)
    d=$STAGE/$2; mkdir -p $d
    sed "s|__BENCH_ARGS__|$3|" kaggle/kernel_template.py | sed "s|^BENCH_ARGS = |os.environ['BENCH_GPUS'] = '2'\nBENCH_ARGS = |" > $d/run.py
    cat > $d/kernel-metadata.json <<EOM
{"id": "$USER_NAME/$2", "title": "$2", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": false,
 "dataset_sources": ["$USER_NAME/pinn4soh-code"], "competition_sources": [], "kernel_sources": []}
EOM
    uvx --from kaggle kaggle kernels push -p $d --accelerator NvidiaTeslaT4 ;;
  kernel-gpu)
    # bash kaggle/push.sh kernel-gpu <slug> "[[run.py args], [run.py args], ...]"   (PC-DVN harness on a GPU)
    # KERNEL_SOURCES='"natsukiseba/pinn4soh-batterylife-extract"' attaches kernel outputs (e.g. the BatteryLife curves)
    d=$STAGE/$2; mkdir -p $d
    python3 -c "import sys; t=open('kaggle/kernel_template_pcdvn.py').read(); open(sys.argv[1],'w').write(t.replace('__RUNS__', sys.argv[2]))" $d/run.py "$3"
    cat > $d/kernel-metadata.json <<EOM
{"id": "$USER_NAME/$2", "title": "$2", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": false,
 "dataset_sources": ["$USER_NAME/pinn4soh-code"], "competition_sources": [], "kernel_sources": [${KERNEL_SOURCES}]}
EOM
    # the newer CLI (2.x) selects the accelerator; Kaggle's T4 machine shape has two T4 GPUs
    uvx --from kaggle kaggle kernels push -p $d --accelerator NvidiaTeslaT4 ;;
  kernel-cpu)
    # same as kernel-gpu, but on a CPU session (for scripts that need no GPU, e.g. pcdvn/fusion.py)
    d=$STAGE/$2; mkdir -p $d
    python3 -c "import sys; t=open('kaggle/kernel_template_pcdvn.py').read(); open(sys.argv[1],'w').write(t.replace('__RUNS__', sys.argv[2]))" $d/run.py "$3"
    cat > $d/kernel-metadata.json <<EOM
{"id": "$USER_NAME/$2", "title": "$2", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": false, "enable_internet": ${INTERNET:-false},
 "dataset_sources": ["$USER_NAME/pinn4soh-code"], "competition_sources": [], "kernel_sources": [${KERNEL_SOURCES}]}
EOM
    $KAGGLE kernels push -p $d ;;
  *) echo "usage: $0 dataset|update|kernel <slug> <args>|kernel-gpu <slug> <runs>|kernel-cpu <slug> <runs>"; exit 1 ;;
esac
