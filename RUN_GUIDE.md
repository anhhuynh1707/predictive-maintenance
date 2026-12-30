# Step-by-step run guide

The project applies PySpark to the lecturer-assigned Machine Failure Predictions dataset. This guide works from a **source-only clone**: data, models, predictions, plots, SQLite databases and checkpoints are generated locally, not required pre-built downloads.

Use either a local Python environment (recommended for the live dashboard, HDFS and Spark Standalone) or the notebook (suitable for a local Jupyter kernel or a Colab environment that supports the pinned dependencies and Java 17). All commands assume the repository root as the working directory. Do not overwrite existing run directories or commit credentials, downloaded data or generated evidence.

## Native Windows 10/11 (PowerShell, no WSL)

**Compatibility status:** This branch contains the native Windows QA candidate. The 157 automated tests, local Parquet smoke test and synthetic streaming verifier passed on macOS with PySpark 4.0.2. The actual Windows 10/11 end-to-end run and full distributed read-back remain pending. Follow the checks below and report any failure; do not interpret macOS tests as Windows validation.

### W1. Install and configure the environment

Install these prerequisites from the official publishers:

- [Git for Windows](https://git-scm.com/download/win), [Miniconda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/windows.html), and a full Windows JDK matching your machine architecture. For an existing JDK 25 installation, follow W1-A to test it directly without installing another JDK. For the supported project baseline, follow W1-B with [JDK 17](https://adoptium.net/temurin/releases/?version=17).
- The project installs **PySpark 4.0.2** (including its Spark runtime) through pip. Do not install a second Spark distribution or set `SPARK_HOME` to a different version. See the [Spark 4.0.2 documentation](https://spark.apache.org/docs/4.0.2/).
- For native Windows filesystem support, provision verified Hadoop native helpers (`winutils.exe` and `hadoop.dll`) matching the Hadoop client version. The pinned PySpark package contains Hadoop **3.4.1** client JARs. The optional HDFS server demo in W7 separately uses Hadoop **3.5.0** and requires [Apache Maven](https://maven.apache.org/download.cgi). Obtain authenticated distributions/source from [Apache Hadoop](https://hadoop.apache.org/releases.html) and the [3.4.1 release](https://hadoop.apache.org/release/3.4.1.html); verify checksums/signatures and use that version's source-build instructions for Windows native binaries if not provided by a trusted build. Do not download arbitrary third-party executable/DLL combinations or disable security protections. If the required native helpers cannot be provisioned, report the affected tests as blocked.

Open PowerShell in VS Code or Windows Terminal. If Conda is not available there, initialize PowerShell from Miniconda Prompt using `conda init powershell`, then reopen the terminal. Use a directory on a local drive (or a mapped drive with a drive letter), not a raw UNC network path. In PowerShell:

```powershell
git clone --branch improvement/native-windows https://github.com/anhhuynh1707/predictive-maintenance.git
Set-Location predictive-maintenance
git branch --show-current
git rev-parse HEAD

# Use a project-local Conda environment; leave Miniconda base unchanged.
# Choose a new, unused .venv directory. Never overwrite an existing environment.
conda create --prefix ./.venv python=3.11 pip -y
conda activate ./.venv
python --version
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements-benchmark.txt
python -m pip check
```

Alternatively, use a named Conda environment (`conda create -n pm-win python=3.11 pip -y`, then `conda activate pm-win`) and install the same requirements. Choose one method; do not create a second Python venv inside an activated Conda environment. If an existing .venv is a standard Python virtual environment rather than a Conda environment, use its `Scripts/Activate.ps1` instead, provided its Python is 3.11 and the exact requirements are installed.

#### W1-A. Use the existing JDK 25 installation (direct compatibility check)

Use this path if you have already installed and configured JDK 25 and want to test the project directly with it. There is no need to install JDK 17 merely to attempt this check. **This is an experimental compatibility check, not a supported or validated configuration:** [Spark 4.0.2](https://spark.apache.org/docs/4.0.2/) officially lists Java 17 and 21. Moreover, its bundled Hadoop 3.4.1 client calls `Subject.getSubject()`, which [throws UnsupportedOperationException on JDK 25](https://docs.oracle.com/en/java/javase/25/docs/api/java.base/javax/security/auth/Subject.html). Installing Java 25 successfully does not resolve this runtime incompatibility.

After activating the Python environment above, use the existing JDK 25 home and the verified Hadoop 3.4.1 native client helpers. If `JAVA_HOME` already points to the correct JDK 25, leave it unchanged; otherwise replace the example path with the actual installed directory.

```powershell
# Uncomment only if JAVA_HOME is not already set to your installed JDK 25.
# $env:JAVA_HOME = 'C:/Program Files/Java/jdk-25'
$env:HADOOP_HOME = 'C:/REPLACE_WITH_VERIFIED_HADOOP_3.4.1'
if (!(Test-Path "$env:JAVA_HOME/bin/java.exe") -or !(Test-Path "$env:JAVA_HOME/bin/javac.exe")) { throw 'Set JAVA_HOME to the actual full JDK 25 directory' }
if (!(Test-Path "$env:HADOOP_HOME/bin/winutils.exe") -or !(Test-Path "$env:HADOOP_HOME/bin/hadoop.dll")) { throw 'Missing verified native Hadoop client helpers' }
$env:Path = "$env:JAVA_HOME/bin;$env:HADOOP_HOME/bin;$env:Path"
$env:SPARK_LOCAL_IP = '127.0.0.1'
$env:PYSPARK_PYTHON = (Get-Command python).Source
$env:PYTHONPATH = (Get-Location).Path

$javaVersion = (& "$env:JAVA_HOME/bin/java.exe" -version 2>&1 | Out-String)
$javaVersion
if ($LASTEXITCODE -ne 0 -or $javaVersion -notmatch 'version "25(?:[.+-]|")') { throw 'The selected JAVA_HOME is not JDK 25' }
(Get-Command java.exe).Source
java -version
javac -version
python -c "import sys,pyspark,pandas,numpy; print(sys.executable, pyspark.__version__, pandas.__version__, numpy.__version__)"
python -m pip check
Get-FileHash -Algorithm SHA256 "$env:HADOOP_HOME/bin/winutils.exe","$env:HADOOP_HOME/bin/hadoop.dll"

$QA = "runtime/native-windows-jdk25-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $QA | Out-Null
# First test the actual Spark gateway and a three-row Parquet write/read.
python -m deployment.smoke_test
if ($LASTEXITCODE -ne 0) { throw 'JDK 25 Spark compatibility check failed; stop here and report the error' }
python -m pytest -q tests
if ($LASTEXITCODE -ne 0) { throw 'JDK 25 full suite failed; stop and report the error' }
python tests/verify_synthetic_stream.py
if ($LASTEXITCODE -ne 0) { throw 'JDK 25 synthetic streaming failed; stop and report the error' }
```

The current JDK 17 validator deliberately rejects Java 25 and is not the version detector for this separate diagnostic; do not modify it or remove the JDK 17 validation from the supported baseline. The actual Spark smoke test must report Java 25 and three matching Parquet rows. If any command fails (including a Java `UnsupportedOperationException` involving `Subject.getSubject` or Hadoop `UserGroupInformation`), retain the error log and mark the JDK 25 run blocked or failed. Do not bypass security checks, replace isolated JARs, change the pinned dependencies, or label an unsuccessful run as passing. Only if all checks succeed may W2–W8 be attempted as additional **experimental** QA, repeating the W1-A session variables in every new terminal. The recorded results must identify JDK 25; they are not equivalent to supported JDK 17 release acceptance. Actual direct JDK 25 support would require a separately reviewed and tested Spark/Hadoop dependency migration.

#### W1-B. Supported project baseline (JDK 17)

Use this path for reproducible project execution or if W1-A fails. Install or extract a full [Temurin JDK 17](https://adoptium.net/temurin/releases/?version=17) for Windows alongside any existing JDK 25. No uninstall, global Java downgrade or system-wide PATH edit is required. The project explicitly validates JDK 17; JDK 21 is supported by Spark but has not been validated for this project.

Set variables for the active PowerShell session **after activating Conda**. Replace both example directories with the actual JDK 17 and verified native Hadoop client installation locations. These assignments affect this terminal and child processes only; JDK 25 can remain the default elsewhere:

```powershell
$env:JAVA_HOME = 'C:/REPLACE_WITH_INSTALLED_OR_EXTRACTED_JDK_17'
# Example: C:/Tools/jdk-17 (do not point at JDK 25 or the bin subfolder).
$env:HADOOP_HOME = 'C:/REPLACE_WITH_VERIFIED_HADOOP_3.4.1'
if (!(Test-Path "$env:JAVA_HOME/bin/java.exe") -or !(Test-Path "$env:JAVA_HOME/bin/javac.exe")) { throw 'A full JDK 17 is required' }
if (!(Test-Path "$env:HADOOP_HOME/bin/winutils.exe") -or !(Test-Path "$env:HADOOP_HOME/bin/hadoop.dll")) { throw 'Missing verified native Hadoop client helpers' }
$env:Path = "$env:JAVA_HOME/bin;$env:HADOOP_HOME/bin;$env:Path"
$env:SPARK_LOCAL_IP = '127.0.0.1'
$env:PYSPARK_PYTHON = (Get-Command python).Source
$env:PYTHONPATH = (Get-Location).Path

# Verify the selected executable and the Java command resolved by this terminal.
& "$env:JAVA_HOME/bin/java.exe" -version
(Get-Command java.exe).Source
java -version
javac -version
python -c "from deployment.platform_utils import java_executable, validate_java17; print(java_executable(), validate_java17())"
if ($LASTEXITCODE -ne 0) { throw 'Select JDK 17 before continuing' }
python -c "import sys,pyspark,pandas,numpy; print(sys.executable, pyspark.__version__, pandas.__version__, numpy.__version__)"
python -c "import pyspark,pathlib; print([p.name for p in (pathlib.Path(pyspark.__file__).parent/'jars').glob('hadoop-client-*.jar')])"
Get-FileHash -Algorithm SHA256 "$env:HADOOP_HOME/bin/winutils.exe","$env:HADOOP_HOME/bin/hadoop.dll"
```

Expected: Python 3.11, Java 17, PySpark 4.0.2, pandas 2.2.3, NumPy 1.26.4, and no broken requirements. The benchmark requirements include the base requirements plus scikit-learn, SciPy, joblib, threadpoolctl and psutil; use them for T3 and Windows HDFS process ownership checks. A pandas 3.x or newer Spark installation is not the pinned reproducibility environment. If a new terminal is opened, activate the same environment and repeat the session-variable setup from the repository root. All Spark/JVM processes, Maven, the live scorer/replay terminals and notebook kernels must inherit the selected JDK 17. Start JupyterLab from the configured PowerShell terminal and restart any previously running kernel. For VS Code's notebook integration, launch VS Code from the configured terminal (close any existing VS Code instance first, saving work) or use the JupyterLab workflow if the selected environment is not inherited. Closing the configured terminal does not change the machine's default JDK 25.

Run these commands in order, stopping on any nonzero exit code. Keep logs private:

```powershell
$QA = "runtime/native-windows-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $QA | Out-Null
python -m pytest -q tests
python -m deployment.smoke_test
python tests/verify_synthetic_stream.py
```

The expected full suite contains 157 tests, with no failures or errors. Require a 3-row Parquet round-trip and successful synthetic checkpoint restart/score parity, idempotency and acknowledgement persistence. A Python-only test pass or a gateway startup error does not establish Spark compatibility.

### W2. Download and verify the dataset

Download the assigned Kaggle v4 CSV from [Machine Failure Predictions](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions). Manually place the extracted file at `data/raw/machine failure.csv`. Do not replace an existing source file without checking its digest.

```powershell
New-Item -ItemType Directory -Path 'data/raw' -Force | Out-Null
# Copy the assigned CSV from its actual download location into data/raw.
$RAW = 'data/raw/machine failure.csv'
$expected = 'dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e'
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $RAW).Hash -ne $expected) { throw 'Wrong dataset version' }
```

### W3. Run the notebook

```powershell
python -m ipykernel install --sys-prefix --name pm-native-windows --display-name "Predictive Maintenance (Windows)"
python -m jupyterlab predictive_maintenance.ipynb
```

Select the registered project kernel, restart it, and run all cells. In VS Code, select the same Python interpreter from .venv (or the named Conda environment). For a noninteractive acceptance run:

```powershell
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=pm-native-windows --output-dir="$QA" --output=executed.ipynb predictive_maintenance.ipynb
```

Confirm no error in any code cell. Keep the executed notebook local. The source notebook uses shared repository modules and generates its own run directory.

### W4. Run the CLI baseline

The notebook and CLI are alternative baseline workflows; for full QA also execute the CLI and its independent verification. Use the same PowerShell session as W1–W2.

```powershell
$RUN = "$QA/baseline/artifacts"
python -m deployment.ingest --source $RAW --storage-uri "$RUN/data" --artifacts-dir "$RUN/ingestion"
python -m deployment.splitting --clean "$RUN/data/clean" --output "$RUN/splits"
python -m deployment.train --split-root "$RUN/splits" --artifacts "$RUN" --run-id assigned-v4
python -m deployment.evaluate freeze-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json"
python -m deployment.evaluate test-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json" --split-root "$RUN/splits" --model-root "$RUN/models" --output "$RUN/evaluation/evaluation.json" --predictions "$RUN/evaluation/test_predictions" --figures "$RUN/figures"
python tests/verify_snapshot_split.py --clean "$RUN/data/clean" --splits "$RUN/splits" --output "$QA/split-verification.json"
python tests/verify_scored_holdout_qa.py "$QA/baseline"
```

Check the exact 10,000 accepted rows, 339 failures, 7,000/1,500/1,500 split counts and 237/51/51 positive counts; validate split determinism, independent model metrics and train-only fitting. See section 4 for interpretation. If using notebook outputs for live scoring/experiments, set `$RUN` to the real notebook run directory.

### W5. Live scoring and dashboard (T1)

Open three PowerShell terminals, activate the same environment and repeat the W1 session-variable setup in each. Set identical paths in all terminals, using the actual completed run and a fresh live directory.

```powershell
$RUN = 'runtime/native-windows-REPLACE/baseline/artifacts'
$LIVE = 'runtime/native-windows-REPLACE/live'
$version = (Get-Content "$RUN/evaluation/threshold.json" -Raw | ConvertFrom-Json).model_version
$MODEL = "$RUN/models/$version"
```

Terminal 1 — scorer:

```powershell
python -m deployment.stream --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold "$RUN/evaluation/threshold.json" --input "$LIVE/input" --checkpoint "$LIVE/checkpoint" --database "$LIVE/operator.sqlite"
```

Terminal 2 — replay:

```powershell
python -m deployment.replay --source "$RUN/splits/test" --manifest "$MODEL/manifest.json" --input "$LIVE/input" --limit 64 --rows-per-file 8 --interval-seconds 0.5
```

Terminal 3 — dashboard:

```powershell
python -m deployment.monitoring --database "$LIVE/operator.sqlite"
```

Open http://127.0.0.1:8765 and confirm 64 unique predictions, matching alert decisions and persistent acknowledgement. Stop the producer first, wait for batches to commit, then use Ctrl+C and wait for the scorer and dashboard to exit cleanly. Restart with the same checkpoint and database only when continuing the same deployment. The bounded demo is not T6.

### W6. Experiments T2–T7

Use the actual completed baseline from W4, the verified CSV from W2, and a new output directory each time.

```powershell
$OUT = "runtime/improvement/windows-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -m deployment.workload --raw $RAW --artifacts "$RUN" --allow-reproduced-policy --output "$OUT/workload"
python -m deployment.engine_comparison prepare --raw $RAW --split-root "$RUN/splits" --fixture-root "$OUT/fixtures"
python -m deployment.engine_comparison run --fixture-root "$OUT/fixtures" --output "$OUT/benchmark" --sizes 10000 100000 --threads 2 --repetitions 3 --warm-runs 1
python -m deployment.feature_ablation --raw $RAW --split-root "$RUN/splits" --output "$OUT/ablation"
python -m deployment.imbalance_experiment --plan-only --raw $RAW --split-root "$RUN/splits" --output "$OUT/imbalance-plan"
python -m deployment.imbalance_experiment --raw $RAW --split-root "$RUN/splits" --output "$OUT/imbalance"
```

Check T2's reconciled validation/holdout cohorts, T3's 12 matched completed trials, T4's five feature configurations and T5's four strategies and 16 sampling plans with no holdout leakage. The acceptance criteria and limitations in section 6 apply equally to Windows.

T6 needs the original historical bundle from the project owner or an exactly matching reproduction, not merely the newly trained baseline. Set `$HIST` to the actual directory holding the authorized historical `models/`, `splits/` and `evaluation/` files. Keep that bundle outside Git.

```powershell
$HIST = 'C:/REPLACE_WITH_HISTORICAL_REFERENCE_DIRECTORY'
$HIST_MODEL = "$HIST/models/assigned-v4-gradient-boosted-trees-weighted"
python -m deployment.recovery_experiment --verify-inputs-only --raw $RAW --source "$HIST/splits/test" --model "$HIST_MODEL/pipeline" --manifest "$HIST_MODEL/manifest.json" --threshold "$HIST/evaluation/threshold.json" --reference "$HIST/evaluation/test_predictions" --output "$OUT/recovery-preflight"
# Run only if the preceding strict preflight succeeds.
python -m deployment.recovery_experiment --raw $RAW --source "$HIST/splits/test" --model "$HIST_MODEL/pipeline" --manifest "$HIST_MODEL/manifest.json" --threshold "$HIST/evaluation/threshold.json" --reference "$HIST/evaluation/test_predictions" --output "$OUT/recovery"
```

Require all 1,500 historical scores to pass the strict comparison, 480 unique predictions in each recovery arm, equal alert decisions, zero missing or duplicate events, acknowledgement persistence, drained backlog, same query ID/new run ID and controlled stop/restart. Without the matching historical bundle T6 remains blocked. Never modify the reference digest or tolerance. T7 remains data-limited as described in section 6.

### W7. HDFS and Spark Standalone (additional distributed QA)

Install Maven and separately provision a verified Hadoop 3.5.0 distribution with its web assets and matching Windows native helpers. Keep the PySpark client Hadoop 3.4.1 environment from W1; the HDFS server commands receive the 3.5.0 home explicitly. Verify that the required loopback ports are available (HDFS: 19000, 19864, 19866, 19867, 19870; Standalone: 17077, 18080–18082). Do not stop services belonging to other users or projects.

```powershell
$HDFS_HOME = 'C:/REPLACE_WITH_VERIFIED_HADOOP_3.5.0'
$MAVEN = (Get-Command mvn.cmd).Source
& $MAVEN -version
if (!(Test-Path "$HDFS_HOME/bin/winutils.exe") -or !(Test-Path "$HDFS_HOME/bin/hadoop.dll")) { throw 'Missing verified Hadoop 3.5.0 native helpers' }
Get-FileHash -Algorithm SHA256 "$HDFS_HOME/bin/winutils.exe","$HDFS_HOME/bin/hadoop.dll"
$HDFS = "$QA/hdfs"
$HDFS_URI = 'hdfs://127.0.0.1:19000/predictive-maintenance'
python -m deployment.hdfs install --runtime "$HDFS" --hadoop-home "$HDFS_HOME" --maven "$MAVEN"
python -m deployment.hdfs start --runtime "$HDFS" --hadoop-home "$HDFS_HOME"
python -m deployment.hdfs status --runtime "$HDFS" --hadoop-home "$HDFS_HOME"
python -m deployment.smoke_test --storage $HDFS_URI
python -m deployment.standalone --workers 2 --logs "$QA/standalone" -- python -m deployment.cluster_probe --uri "$HDFS_URI/probe" --expected-executors 2 --output "$QA/cluster-probe.json"
python -m deployment.ingest --source $RAW --storage-uri "$HDFS_URI/ingestion" --artifacts-dir "$QA/hdfs-ingestion"
python tests/verify_assigned_data_qa.py --raw $RAW --local "$RUN/data/clean" --hdfs "$HDFS_URI/ingestion/clean" --splits "$RUN/splits" --output "$QA/hdfs-assigned-verification.json"
python tests/verify_release_stream.py --policy "$RUN/evaluation/threshold.json" --model-root "$RUN/models" --splits "$RUN/splits" --hdfs-run "$HDFS_URI/frozen-stream" --runtime "$QA/hdfs-stream" --output "$QA/hdfs-stream-verification.json"
$version = (Get-Content "$RUN/evaluation/threshold.json" -Raw | ConvertFrom-Json).model_version
$MODEL = "$RUN/models/$version"
python -m deployment.benchmark --source "$RUN/splits/test" --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold "$RUN/evaluation/threshold.json" --storage-root "$HDFS_URI/benchmark-replay" --output-dir "$QA/replay-benchmark" --figure "$QA/replay-benchmark/performance_comparison.png"
python -m deployment.optimization --output "$QA/skew.json"
```

Always stop the owned HDFS instance after the demo, including after a failed check:

```powershell
python -m deployment.hdfs stop --runtime "$HDFS"
```

Require one live DataNode, exact Parquet read-back for the smoke and assigned-data checks, two workers **and two executors completing tasks**, full HDFS stream parity and restart, and a clean shutdown. A successful worker registration alone does not establish distributed read-back. If HDFS fails, inspect the runtime logs; do not force-kill an unverified PID or delete a checkpoint to conceal the error. Do not claim success just because a service starts.

### W8. Record Windows QA results

Record the operating system, Git commit, Python/JDK/PySpark/Hadoop versions, command exit codes, and the actual result for each test (pass, fail, blocked or not tested). Keep datasets, models and generated logs/evidence local. Native Windows acceptance requires successful execution on the actual machine with the supported configuration; a sandbox, unsupported JDK or missing prerequisite is a blocker, not a pass. Record JDK 25 exploratory results separately. For common errors, see section 8.

---

## 1. Set up and check the environment (macOS/Linux)

On macOS/Linux:

```bash
git clone --branch improvement/native-windows https://github.com/anhhuynh1707/predictive-maintenance.git
cd predictive-maintenance
python3.11 --version
java -version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
export SPARK_LOCAL_IP=127.0.0.1
```

Use Python 3.11 and JDK 17. On Apple Silicon, native ARM64 builds are recommended. If necessary, set `JAVA_HOME` to the JDK 17 directory and add `$JAVA_HOME/bin` to `PATH`. For macOS:

```bash
export JAVA_HOME="$(/usr/libexec/java_home -v 17)"
export PATH="$JAVA_HOME/bin:$PATH"
java -version
python -c 'import pyspark; print(pyspark.__version__)'
```

Expected: Java 17, PySpark 4.0.2 and no broken package requirements. Windows users should follow W1–W8 above; the numbered sections below use a POSIX shell. Spark requires a local JVM gateway and local inter-process sockets; restricted sandboxes may prevent it from starting.

Run the source tests and small smoke checks before downloading data:

```bash
python -m pytest -q tests
python -m deployment.smoke_test
PYTHONPATH=. python tests/verify_synthetic_stream.py
```

The full suite should have zero failures and zero errors. An ingestion setup error such as `[JAVA_GATEWAY_EXITED]` or `java.net.SocketException: Operation not permitted` is **not** a passing Spark test. If the sandbox prevents Spark from starting, run the remaining non-Spark tests as a diagnostic only:

```bash
python -m pytest -q tests --ignore=tests/test_ingest_quality.py
```

The smoke test should verify all 3 Parquet rows and clean its temporary probe. The synthetic streaming verifier checks scoring parity, checkpoint identity, duplicate idempotency and acknowledgement persistence; it requires Spark and is not a substitute for the real-data recovery experiment.

## 2. Download and verify the assigned data

The assigned data is Kaggle version 4 of [Machine Failure Predictions](https://www.kaggle.com/datasets/shashanknecrothapa/machine-failure-predictions). Download only the assigned CSV and verify the exact version:

```bash
mkdir -p data/raw
curl --fail --location \
  'https://api.kaggle.com/v1/datasets/download/shashanknecrothapa/machine-failure-predictions?datasetVersionNumber=4' \
  --output data/machine-failure-predictions.zip
unzip -n data/machine-failure-predictions.zip 'machine failure.csv' -d data/raw
printf '%s  %s\n' dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e \
  'data/raw/machine failure.csv' | shasum -a 256 -c
```

If the archive download requires Kaggle authentication, obtain the file manually while signed in and place it in the same directory; do not store tokens in source control. On Linux, `sha256sum -c` can replace `shasum -a 256 -c`. The expected result is `data/raw/machine failure.csv: OK`. Do not proceed with an incompatible CSV.

## 3. Run the reproducible notebook (one option)

JupyterLab uses the repository's shared `deployment.*` modules; it is not an independent copy of the implementation. Start it from the project directory and select the project's Python kernel:

```bash
python -m jupyterlab predictive_maintenance.ipynb
```

Restart the kernel and run all cells. The notebook creates a fresh `artifacts/notebook/<run-id>/` directory and trains the baseline candidates, freezes the model and cutoff, evaluates the historical holdout, audits alert workload, and runs bounded 64-record replay. Optional existing historical verification summaries are clearly identified as previously recorded evidence.

For command-line execution without modifying the source notebook:

```bash
NB_OUT="runtime/notebook-execution-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$NB_OUT"
python -m nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=1800 \
  --output-dir="$NB_OUT" \
  --output=predictive_maintenance_executed.ipynb \
  predictive_maintenance.ipynb
```

Confirm that every code cell executed and reported no errors. The tracked notebook is intentionally source-only; do not replace it with the executed copy.

### Colab alternative

If using Colab, choose a runtime compatible with Python 3.11 and Java 17, clone the repository, change to the project directory, install `requirements.txt`, obtain the verified CSV under `data/raw/`, then run the repository notebook with that directory as its working directory. For example, run setup in a separate Colab cell:

```python
!git clone --branch improvement/native-windows https://github.com/anhhuynh1707/predictive-maintenance.git
%cd predictive-maintenance
!python --version
!java -version
%pip install -r requirements.txt
```

Ensure a compatible JVM and Python environment before running the notebook; restart the runtime after dependency installation if required. Download and verify the CSV using the commands from section 2, adapting shell commands to notebook cells. Colab storage is ephemeral: explicitly save any outputs you want to retain. The local live HTTP dashboard, HDFS and standalone worker demos are better suited to a normal local machine; a notebook runtime alone does not imply they have been tested.

## 4. Run the equivalent baseline locally (alternative to the notebook)

Create a fresh run directory. Keep its path for later experiments; on repeat, choose a different path.

```bash
export SPARK_LOCAL_IP=127.0.0.1
export RUN="runtime/baseline-$(date +%Y%m%d-%H%M%S)"
python -m deployment.ingest --source 'data/raw/machine failure.csv' --storage-uri "$RUN/data" --artifacts-dir "$RUN/ingestion"
python -m deployment.splitting --clean "$RUN/data/clean" --output "$RUN/splits"
python -m deployment.train --split-root "$RUN/splits" --artifacts "$RUN" --run-id assigned-v4
python -m deployment.evaluate freeze-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json"
python -m deployment.evaluate test-spark --development "$RUN/validation/assigned-v4" --policy "$RUN/evaluation/threshold.json" --split-root "$RUN/splits" --model-root "$RUN/models" --output "$RUN/evaluation/evaluation.json" --predictions "$RUN/evaluation/test_predictions" --figures "$RUN/figures"
```

Verify the split manifest and model version in the frozen policy:

```bash
cat "$RUN/splits/manifest.json"
cat "$RUN/evaluation/threshold.json"
```

The assigned 10,000 rows include 339 failures. The deterministic class-stratified split is 7,000 training rows (237 failures), 1,500 validation rows (51 failures), and 1,500 historical holdout rows (51 failures). Preprocessing and candidate fitting are train-only. The fold and validation metrics select a model and freeze its inclusive alert cutoff under the validation false-positive-rate budget. Evaluation scores the historical holdout after freezing. Do not tune against holdout results.

For the local CLI run above, independently check split determinism and feature leakage guards:

```bash
PYTHONPATH=. python tests/verify_snapshot_split.py --clean "$RUN/data/clean" --splits "$RUN/splits" --output "$RUN/verification/splits.json"
```

The additional metric verifier, `tests/verify_scored_holdout_qa.py`, expects a project-shaped directory containing `artifacts/`. If desired, reproduce the baseline using `RUN=runtime/full-check/artifacts` (choose a fresh parent), then invoke `PYTHONPATH=. python tests/verify_scored_holdout_qa.py runtime/full-check`. It independently recomputes fold AP and held-out score metrics using Spark.

If using the notebook output instead, set `RUN` to the actual generated `artifacts/notebook/<run-id>` path rather than retraining. A source-only clone does not contain a pre-trained model bundle.

## 5. Start and inspect live scoring

Use the same completed `RUN` directory, and choose a fresh shared streaming path (all three terminals must use **exactly the same paths**, with the project environment activated).

```bash
export RUN=runtime/baseline-REPLACE_WITH_YOUR_RUN
export LIVE=runtime/live-demo-REPLACE_WITH_UNIQUE_ID
export MODEL="$RUN/models/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_version"])' "$RUN/evaluation/threshold.json")"
```

Terminal 1 — start the scorer:

```bash
python -m deployment.stream --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" --threshold "$RUN/evaluation/threshold.json" --input "$LIVE/input" --checkpoint "$LIVE/checkpoint" --database "$LIVE/operator.sqlite"
```

Terminal 2 — publish a bounded batch of 64 held-out sensor records:

```bash
python -m deployment.replay --source "$RUN/splits/test" --manifest "$MODEL/manifest.json" --input "$LIVE/input" --limit 64 --rows-per-file 8 --interval-seconds 0.5
```

Terminal 3 — serve the operator dashboard:

```bash
python -m deployment.monitoring --database "$LIVE/operator.sqlite"
```

Open http://127.0.0.1:8765. Confirm progress, the prediction count, alert identities and acknowledgement persistence. The failure score is the model's same-row classification score (not a calibrated probability of a future failure); an alert crosses the inclusive cutoff. Replay event time is simulated. Detection/delivery latency measures the software pipeline, not verified physical warning lead time. The assigned snapshot dataset cannot establish the latter.

Stop the producer first, wait for the last batches to commit, then stop the scorer and dashboard with Ctrl+C. To rehearse graceful checkpoint recovery, restart the scorer using the same model, policy, input, checkpoint and SQLite database and send uniquely identified new records. Use a new input/checkpoint/database for an intentionally new deployment. See [deployment runbook](deployment/README.md) for operator instructions and precise metric definitions.

## 6. Reproduce the additional experiments

Use the same completed baseline directory and a new local evidence directory. Do not reuse an existing experiment output path, including a partially failed run.

```bash
# RUN must identify the actual completed run from section 3 or 4.
export OUT="runtime/improvement/reproduce-$(date +%Y%m%d-%H%M%S)"
```

### T2 — Frozen-cutoff workload

```bash
python -m deployment.workload --raw 'data/raw/machine failure.csv' --artifacts "$RUN" --allow-reproduced-policy --output "$OUT/workload"
```

This audit uses the reproduced run's own frozen policy and separately reconciles the validation and historical holdout predictions. It generates `workload.json`, `workload.csv`, `precision_recall.png` and `confusion_matrix.png`. It can operate on existing local Parquet with Java installed, without starting a Spark session.

For context, the original historical released model `assigned-v4-gradient-boosted-trees-weighted` with cutoff 0.6535234482646377 was independently audited using the original assigned data and locally retained evidence:

| Cohort | AP | Precision | Recall | FPR | Detections | Misses | False alerts | True negatives | False alerts / 1,000 records |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.8606 | 0.4174 | 0.9412 | 4.624% | 48 | 3 | 67 | 1,382 | 44.67 |
| Historical holdout | 0.7628 | 0.3357 | 0.9216 | 6.418% | 47 | 4 | 93 | 1,356 | 62.00 |

Strict historical auditing (omit `--allow-reproduced-policy`) requires the original candidate/model/cutoff and exact semantic score-content hashes for both cohorts, not merely rounded metrics. It is only appropriate when the original evidence or an exactly matching reproduction is available:

```bash
python -m deployment.workload --raw 'data/raw/machine failure.csv' --artifacts "$RUN" --output "$OUT/workload-historical"
```

These are **historical** values, not new Spark training results. The validation-constrained cutoff does not guarantee that FPR stays below 5% in the holdout. The workload audit reports AP bootstrap and conditional binomial uncertainty; neither demonstrates generalization to a new asset or time period.

### T3 — Matched local engine comparison

```bash
python -m pip install -r requirements-benchmark.txt
python -m deployment.engine_comparison prepare --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --fixture-root "$OUT/fixtures"
python -m deployment.engine_comparison run --fixture-root "$OUT/fixtures" --output "$OUT/benchmark" --sizes 10000 100000 --threads 2 --repetitions 3 --warm-runs 1
```

The preparation command produces a shared fixture at 10k rows plus a 100k-row replicated systems workload. Use the same fixed split roles and train-fitted feature transforms for Spark ML and scikit-learn. The larger fixture is not a fresh labeled dataset or independent evidence of model quality. Report timings and metrics only if **both engines** complete on matched fixtures. The run records per-trial artifacts and `results.json`; a failed or incomplete run does not establish a speed comparison.

### T4 and T5 — Feature ablation and class-imbalance experiments

```bash
python -m deployment.feature_ablation --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --output "$OUT/ablation"
python -m deployment.imbalance_experiment --plan-only --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --output "$OUT/imbalance-plan"
python -m deployment.imbalance_experiment --raw 'data/raw/machine failure.csv' --split-root "$RUN/splits" --output "$OUT/imbalance"
```

Feature ablation compares raw/engineered feature sets on fixed development folds and validation. The imbalance experiment compares unweighted, class-weighted, oversampled and undersampled GBT fitting. All sampling is confined to the permitted training population. Validation keeps natural prevalence; neither experiment evaluates or tunes on historical holdout. Both commands verify the raw CSV and pinned split/fold assignments before using train/validation partitions. These are development-only comparisons, not a new release model. Full runs save `summary.json`, `paired_folds.csv`, `validation_summary.csv`, `development_comparison.png` and `validation_precision_recall.png`.

The offline plan-only check calculates 16 fold/final sampling plans without model fitting or Spark startup and writes `sampling_plan.json`. On the actual assigned partitions, the final unweighted/weighted plans keep 6,763 negatives and 237 positives; oversampling keeps 6,763 of each (with repeated minority events), undersampling keeps 237 of each. Model fitting and validation metrics still require running the full experiment.

### T6 — Controlled query restart (historical fixed model)

This experiment requires the **original historical release model/cutoff and matching holdout reference**, or a local reproduced bundle with identical required reference scores. A different trained model or policy is deliberately rejected. This is a query stop/restart experiment during replay with the same driver, producer, checkpoint and SQLite sink — not a crash test.

```bash
# Use this command only if the completed run matches the historical release.
MODEL="$RUN/models/assigned-v4-gradient-boosted-trees-weighted"
# Verify historical input provenance without starting Spark; does not run the model.
python -m deployment.recovery_experiment --verify-inputs-only \
  --raw 'data/raw/machine failure.csv' \
  --source "$RUN/splits/test" --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" \
  --threshold "$RUN/evaluation/threshold.json" --reference "$RUN/evaluation/test_predictions" \
  --output "$OUT/recovery-preflight"

# Only after preflight succeeds, run the full comparison with a new output path.
python -m deployment.recovery_experiment \
  --raw 'data/raw/machine failure.csv' \
  --source "$RUN/splits/test" --model "$MODEL/pipeline" --manifest "$MODEL/manifest.json" \
  --threshold "$RUN/evaluation/threshold.json" --reference "$RUN/evaluation/test_predictions" \
  --output "$OUT/recovery"
```

The offline preflight writes `preflight.json` and authenticates the complete 1,500-row historical reference and matching replay source. A successful preflight status `inputs_verified_model_not_run` is not a recovery pass. The full run also requires the loaded model to match all 1,500 historical scores within 1e-10 with identical alert decisions before replay. Review `recovery.json`, the recorded provenance, replay publications, per-query progress, score/decision parity and alert acknowledgement checks before interpreting timing. If preflight rejects a reproduced bundle, do not bypass it; the ordinary streaming demo in section 5 remains available. A source-only clone does not include the archived original model or evidence.

### T7 — Future early-warning feasibility

There is no verified recurring asset ID linked to observations, failure incidents and repair/maintenance timestamps in the assigned data. Genuine early-warning requires an authorized longitudinal data source, observable prediction times and outcomes, an advance horizon, and leakage-safe chronological/asset-aware evaluation. No genuine lead-time or maintenance savings estimate is claimed or generated by this run guide.

## 7. Additional distributed and baseline benchmark demos

The [deployment runbook](deployment/README.md#distributed-storage-and-spark) contains the HDFS 3.5.0 and Spark Standalone commands. HDFS requires a separately installed Java 17, Maven, and Hadoop distribution; verify that HDFS is running and accessible before switching the storage URI. Ensure the driver and workers can access shared paths. Stop HDFS after the test.

The [performance benchmark section](deployment/README.md#performance-benchmarks) shows the original paired streaming configurations and the synthetic join-skew experiment. They are distinct from the matched local engine comparison in T3. Use a fresh output directory and interpret metrics only after all arms complete with score/decision parity.

## 8. Troubleshooting

| Issue | Recommended check |
|---|---|
| Windows native Hadoop helper missing or incompatible | Verify version-matched, authenticated `winutils.exe` and `hadoop.dll`, correct `HADOOP_HOME`, and its bin directory on PATH. Do not mix Hadoop client/server native binaries. |
| Windows path errors | Use local or mapped drive-letter paths; quote paths containing spaces and avoid raw UNC paths. |
| Python/pandas/Spark version mismatch | Activate the intended environment and install the exact pinned requirements using `python -m pip`; run `python -m pip check`. |
| Java reports 25, 23 or another unexpected version | For a direct JDK 25 diagnostic follow W1-A. For the supported baseline follow W1-B (JDK 17). Keep existing JDKs installed. Restart previously running notebook kernels after changing the selected Java environment. |
| JDK 25 error mentioning `Subject.getSubject` or `UserGroupInformation` | The pinned Hadoop client uses an API unsupported by JDK 25. Record the failure and stop; no guide-only change can fix it. Use W1-B or plan a separate, tested dependency upgrade. |
| Java gateway exits | Confirm JDK 17, `JAVA_HOME`, local permissions and that localhost socket binds are allowed. |
| `PermissionError: Operation not permitted` from a Jupyter kernel launch | The environment may block localhost ports. Use a conventional local machine or appropriate notebook runtime; do not report that run as complete. |
| Bare pytest collects duplicate archived test modules | Use `python -m pytest -q tests`. |
| CSV fails checksum or schema | Obtain the exact Kaggle v4 CSV; do not force or substitute data. |
| A write fails because a path exists | Select a new baseline/experiment output directory; no overwrite is expected. |
| Dashboard shows no recent activity | Check matching input/checkpoint/database configuration, replay terminal output, scorer progress and local port 8765. |
| Benchmark dependencies unavailable | Install `requirements-benchmark.txt` in the project environment; run `python -m pip check`. Do not compare a single-engine partial result. |
| Recovery experiment rejects its inputs | Check the historical model and immutable cutoff, exact CSV, split/reference provenance. Do not change the acceptance checks to force a pass. |

Use `python -m deployment.<module> --help` for supported CLI options. Keep the source notebook output-free. Run on an environment where explicit Spark/Jupyter permissions allow real execution; neither passing Python-only tests nor an earlier generated plot proves a new Spark run succeeded.
