

\# ReviewGuard — Reproducibility Guide



\## 1. Purpose



This guide accompanies the research project:



\*\*Comparative Evaluation of Machine Learning and Transformer-Based Models for Detecting Deceptive and AI-Generated Online Reviews\*\*



Author: Kosisochukwu Ogbuanya  

Institution: Fisk University



Repository:

https://github.com/Kosiso7-og/fake-review-detection



The guide provides instructions for obtaining datasets, preparing experimental partitions, accessing trained model artifacts, reproducing experiments, and running the ReviewGuard application.



Two reproduction pathways are available:



\- Application reproduction using existing trained model artifacts.

\- Experimental reproduction through model training and evaluation.



\## 2. Environment Setup



The original development environment used:



\- Windows

\- Python 3.13.7

\- Node.js 22.20.0

\- npm 10.9.3

\- CPU-based transformer training and inference



Clone the repository:



```powershell

git clone https://github.com/Kosiso7-og/fake-review-detection.git

cd fake-review-detection

```



Create and activate a virtual environment:



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



Install the research dependencies:



```powershell

python -m pip install -r requirements.txt

python -m pip check

```



Create the required dataset directories:



```powershell

New-Item -ItemType Directory -Force -Path data/raw

New-Item -ItemType Directory -Force -Path data/raw/op\_spam\_ai

New-Item -ItemType Directory -Force -Path data/processed

```



\## 3. Dataset Acquisition



The datasets are excluded from version control. Users must obtain them separately in accordance with the original providers' access and usage conditions.



\### 3.1 Ott Deceptive Opinion Spam Corpus



Original corpus:



https://myleott.com/op\_spam\_v1.4.zip



Required local file:



```text

data/raw/deceptive-reviews.csv

```



Expected dataset characteristics:



\- 1,600 reviews

\- 800 truthful reviews

\- 800 deceptive reviews

\- Positive and negative sentiment categories



Required CSV columns include:



\- text

\- deceptive

\- polarity

\- hotel



The original corpus archive and the CSV representation used in this project are not necessarily identical file distributions.



The exact download source of the original CSV representation has not been independently verified. Consequently, obtaining the original corpus alone does not guarantee identical CSV row ordering or byte-level reproducibility.



\### 3.2 MAiDE-up Dataset



Dataset repository:



https://github.com/MichiganNLP/multilingual\_reviews\_deception



Required local file:



```text

data/raw/all\_data.csv

```



The research uses the English-language subset containing:



\- 2,000 reviews

\- 1,000 human-written reviews

\- 1,000 GPT-4-generated reviews

\- 100 hotels



Required columns include:



\- Review\_Language

\- Upside\_Review

\- Downside\_Review

\- source

\- Hotel Name

\- City Name



The positive and negative review text fields are combined to construct the review input.



The dataset must be used in accordance with its original research and educational usage conditions.



\### 3.3 External Ott/Llama Dataset



Source repository:



https://github.com/dbuscaldi/op\_spam\_AI



Obtain the following archives:



```text

data/raw/op\_spam\_ai/generated\_LLama\_negative.zip

data/raw/op\_spam\_ai/generated\_LLama\_positive.zip

```



The external evaluation dataset combines truthful Ott reviews with Llama-generated reviews.



After removing empty reviews and normalized duplicates, the resulting dataset contains:



\- 796 human-written reviews

\- 790 AI-generated reviews

\- 1,586 total reviews



This dataset is used for external evaluation rather than target-domain model training.



\## 4. Dataset Integrity Verification



The following SHA-256 checksums were recorded from the exact raw files used in the original research environment.



\### all\_data.csv



```text

BA7E6C05F81FE4C7D05CEFB4B6AB8650A80020B4986156C14A9ED1AAD0F81D5E

```



\### deceptive-reviews.csv



```text

E98F9F9497FB9E056B7F5870B2FD551E706DCCA8DE3FD8269F9F1F0DE71E3A77

```



\### generated\_LLama\_negative.zip



```text

AABB852F6958443E9CA88978355ACC26CFAB78E920A1948486F5F863567810CF

```



\### generated\_LLama\_positive.zip



```text

386F7E1C53D9EF34F47164200DE63D5CC9295D0D70E28D1D787C1474DE35E37E

```



To calculate local checksums:



```powershell

Get-ChildItem data\\raw -Recurse -File |

&#x20;   Get-FileHash -Algorithm SHA256 |

&#x20;   Format-List

```



Matching checksums confirm byte-level identity with the original research files.



A checksum mismatch may indicate differences in dataset versions, formatting, encoding, row ordering, or file contents.



\## 5. Dataset Preparation



Execute all commands from the repository root with the Python virtual environment activated.



\### 5.1 Prepare the English MAiDE-up Dataset



```powershell

python src/prepare\_maide\_dataset.py

```



Expected output:



```text

data/processed/maide\_english.csv

```



Expected total: 2,000 reviews.



\### 5.2 Prepare the Random-Split Dataset



```powershell

python src/split\_maide\_dataset.py

python src/split\_maide\_transformer.py

```



The primary random split contains:



\- 1,600 development reviews

\- 400 test reviews



Transformer training uses a separate validation partition constructed from the development data.



\### 5.3 Prepare the Hotel-Disjoint Dataset



```powershell

python src/split\_maide\_by\_hotel.py

```



Expected outputs:



```text

data/processed/maide\_english\_hotel\_train.csv

data/processed/maide\_english\_hotel\_test.csv

results/maide\_hotel\_disjoint\_split.csv

```



Expected partition:



| Partition | Hotels | Reviews |

|---|---:|---:|

| Development | 80 | 1,600 |

| Final test | 20 | 400 |



The script sorts unique hotel names before partitioning them using random seed 42.



The script verifies that no hotel appears in both partitions and that no reviews are lost.



\### 5.4 Prepare the Hotel-Disjoint Transformer Dataset



```powershell

python src/split\_maide\_hotel\_transformer.py

```



Expected outputs:



```text

data/processed/maide\_english\_hotel\_transformer\_train.csv

data/processed/maide\_english\_hotel\_transformer\_validation.csv

results/maide\_hotel\_transformer\_split\_summary.csv

```



Expected partition:



| Partition | Hotels | Reviews |

|---|---:|---:|

| Training | 64 | 1,280 |

| Validation | 16 | 320 |

| Final test | 20 | 400 |



All three hotel partitions are mutually exclusive.



The original final test partition remains unchanged.



\### 5.5 Prepare the External Evaluation Dataset



Generate the intermediate Llama dataset audit before preparing the combined dataset:



```powershell

python src/inspect\_llama\_dataset.py

python src/prepare\_llama\_external\_test.py

```



The preparation script requires:



```text

results/llama\_dataset\_audit.csv

```



Expected final output:



```text

data/processed/llama\_external\_test.csv

```



Expected total: 1,586 reviews.



The preparation procedure removes empty Llama reviews, combines human and AI-generated reviews, removes normalized duplicates within each class, and shuffles the dataset using random seed 42.



\## 6. Trained Model Artifacts



The trained model artifacts are excluded from GitHub because of their size and distribution considerations.



A local archive was prepared containing the final trained model directories and classical model artifacts.



\### 6.1 Artifact Access



Restricted artifact folder:



https://drive.google.com/drive/folders/1TM2s2CDlT8ttsVIE0TPiZu1xUYiv-4Jv?usp=sharing



Archive name:



```text

ReviewGuard-Models.zip

```



Approximate archive size: 707.53 MiB.



Access is subject to authorization and applicable dataset and model usage conditions.



The archive is not presented as a publicly redistributable resource. If access cannot be granted, the corresponding training scripts provide an alternative reproduction pathway.



\### 6.2 Archive Integrity



Expected SHA-256 checksum:



```text

2D78B0DBA8E40B2067BB76AEF618C887FB8471757851CB7F4935245D67A46574

```



After downloading the archive, verify it:



```powershell

Get-FileHash .\\ReviewGuard-Models.zip -Algorithm SHA256

```



\### 6.3 Extract the Artifacts



Place the downloaded archive in the repository root.



For a fresh repository without an existing models directory:



```powershell

Expand-Archive -Path .\\ReviewGuard-Models.zip -DestinationPath .

```



The expected directory structure is:



```text

models/

&#x20;   maide\_hotel\_svm.joblib

&#x20;   maide\_hotel\_tfidf.joblib

&#x20;   distilbert-maide/

&#x20;   distilbert-maide-hotel/

&#x20;   distilbert-ott/

```



Each transformer directory contains the final model configuration, weights, tokenizer files, and training arguments.



Intermediate training checkpoints are excluded.



The application primarily requires:



```text

models/maide\_hotel\_svm.joblib

models/maide\_hotel\_tfidf.joblib

models/distilbert-maide-hotel/

```



Only trusted serialized model artifacts should be loaded.



\## 7. Experimental Reproduction



The following commands document the intended research execution sequence.



Run training and evaluation commands in a separate clone or backed-up research environment because some scripts write to existing result files or model directories.



\### 7.1 Traditional Deception Detection



```powershell

python src/train\_baseline.py

python src/train\_svm.py

python src/train\_naive\_bayes.py

python src/train\_random\_forest.py

```



These experiments evaluate classical TF-IDF-based classifiers using the Ott dataset.



\### 7.2 AI-Generated Review Detection



After preparing the MAiDE-up random partitions:



```powershell

python src/train\_maide\_logistic\_regression.py

python src/train\_maide\_svm.py

python src/train\_maide\_naive\_bayes.py

python src/train\_maide\_random\_forest.py

python src/train\_distilbert.py

python src/evaluate\_distilbert.py

```



\### 7.3 Hotel-Disjoint Evaluation



After preparing the hotel-disjoint partitions:



```powershell

python src/train\_maide\_hotel\_svm.py

python src/evaluate\_maide\_hotel\_svm\_repeated.py

python src/train\_distilbert\_hotel.py

python src/evaluate\_distilbert\_hotel.py

```



Repeated SVM evaluation uses:



```text

42, 7, 21, 84, 100

```



Transformer experiments use a single seed per reported experimental condition.



\### 7.4 External Generalization



After preparing the external dataset and the hotel-disjoint models:



```powershell

python src/check\_llama\_maide\_overlap.py

python src/check\_llama\_maide\_similarity.py

python src/evaluate\_llama\_external\_svm.py

python src/evaluate\_llama\_external\_distilbert.py

python src/compare\_llama\_external\_models.py

```



No target-domain training is performed.



\### 7.5 External Error Analysis



After generating the external model predictions:



```powershell

python src/analyze\_llama\_external\_errors.py

python src/analyze\_llama\_review\_length.py

python src/analyze\_llama\_length\_overlap.py

python src/analyze\_llama\_matched\_subset.py

```



\### 7.6 Linguistic Analysis



```powershell

python src/analyze\_llama\_linguistic\_features.py

python src/analyze\_llama\_length\_controlled\_features.py

python src/test\_llama\_linguistic\_significance.py

```



These experiments investigate linguistic associations with model errors, including review-length-controlled comparisons and multiple-testing correction.



\### 7.7 Cross-Task Generalization



```powershell

python src/evaluate\_cross\_task\_generalization.py

python src/train\_evaluate\_distilbert\_ott.py

```



The transformer training script requires an appropriate fresh output directory. An existing nonempty model directory may cause the script to stop rather than overwrite saved weights.



These experiments train models on traditional deception labels and evaluate transfer to human-versus-AI authorship classification.



The two tasks represent different classification constructs.



\## 8. Expected Research Results



The following values are reference results from the original research, not guarantees of identical performance in every environment.



\### 8.1 AI-Generated Review Detection



| Model | Random-split accuracy |

|---|---:|

| Logistic Regression | 92.50% |

| Linear SVM | 92.75% |

| Multinomial Naive Bayes | 88.50% |

| Random Forest | 90.25% |

| DistilBERT | 93.50% |



\### 8.2 Hotel-Disjoint Evaluation



| Model | Accuracy |

|---|---:|

| Linear SVM | 92.50% |

| DistilBERT | 94.00% |



Repeated SVM evaluation:



\- Mean accuracy: 92.85%

\- Standard deviation: approximately 0.42 percentage points



Paired McNemar comparison:



\- p-value: approximately 0.4177



The observed difference was not statistically significant. This does not establish model equivalence.



\### 8.3 External Evaluation



| Model | Accuracy | AI recall | AI F1 |

|---|---:|---:|---:|

| Linear SVM | 50.38% | 11.65% | 18.95% |

| DistilBERT | 56.62% | 18.73% | 30.08% |



\### 8.4 Cross-Task Generalization



| Model | Ott internal accuracy | MAiDE-up transfer accuracy |

|---|---:|---:|

| Logistic Regression | 88.44% | 55.70% |

| Linear SVM | 88.44% | 57.55% |

| Multinomial Naive Bayes | 86.56% | 60.85% |

| Random Forest | 86.25% | 55.20% |

| DistilBERT | 86.25% | 75.40% |



\## 9. Baseline Consistency Audit



A supplementary audit was conducted to investigate differences between the original classical baseline results and the standardized cross-task results.



Execute:



```powershell

python src/audit\_baseline\_consistency.py

```



Generated outputs:



```text

results/baseline\_consistency\_audit.csv

results/baseline\_split\_audit.csv

```



Although both partitioning configurations used an 80/20 stratified split and random seed 42, encoding class labels before partitioning changed the resulting sample allocation.



Observed partition overlap:



\- Training reviews per partition: 1,280

\- Shared training reviews: 1,024

\- Test reviews per partition: 320

\- Shared test reviews: 64

\- Test-set overlap: 20%



Audit results:



| Model | String-label partition, string labels | String-label partition, numerical labels | Numerical-label partition, numerical labels |

|---|---:|---:|---:|

| Logistic Regression | 87.50% | 87.50% | 88.44% |

| Linear SVM | 86.88% | 86.88% | 88.44% |

| Multinomial Naive Bayes | 87.50% | 87.50% | 86.56% |

| Random Forest | 86.88% | 87.19% | 86.25% |



The original SVM implementation already encoded labels before stratification, explaining its originally reported accuracy of 88.44%.



All four standardized classical baseline accuracies were reproduced exactly.



The original Logistic Regression, Naive Bayes, and Random Forest scores were reproduced using the string-label partition. The original Naive Bayes and Random Forest implementations were not independently inspected during this supplementary audit.



The original historical results have been preserved rather than replaced.



Future experiments should preserve explicit partition indices and standardize label encoding before splitting.



\## 10. Running the ReviewGuard Application



Ensure that the required processed datasets and trained model artifacts are available before starting the application.



\### 10.1 Start the Backend



From the repository root:



```powershell

python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

```



Backend documentation:



http://127.0.0.1:8000/docs



Health endpoint:



http://127.0.0.1:8000/health



\### 10.2 Start the Frontend



Open a second terminal:



```powershell

cd frontend

npm install

npm run dev

```



Open the local URL displayed by Vite, normally:



http://localhost:5173



The application provides:



\- Research dashboard

\- Dataset documentation

\- Research results and visualizations

\- Interactive review detection

\- Experiment Lab



\### 10.3 Application Verification



Verify that:



1\. The backend health endpoint reports successful model loading.

2\. The dashboard displays the saved research results.

3\. The Review Detector returns SVM and DistilBERT predictions.

4\. The Experiment Lab executes a classical model experiment.

5\. The pretrained transformer evaluation returns classification metrics.



Live experiment outputs do not replace the historical research results.



\## 11. Reproducibility Limitations



The following limitations remain:



\- Raw datasets are not distributed through GitHub.

\- The exact original Ott CSV download location remains unverified.

\- Access to the trained model archive requires authorization and applicable redistribution permission.

\- The uploaded archive and its remote access permissions have not been independently verified.

\- Transformer training was performed using one random seed per experimental condition.

\- Exact numerical results may vary with dependency versions, hardware, operating system, and computational determinism.

\- The external evaluation changes multiple factors simultaneously, including generator, dataset, prompt construction, and review characteristics.

\- The external evaluation does not isolate the causal contribution of individual distribution-shift factors.

\- This complete reproduction guide has not been independently executed end-to-end in a fresh environment.



The guide improves transparency and provides a practical reproduction pathway without claiming that independent reproduction has already been completed.



\## 12. Additional Research Documentation



See:



\- \[Main README](README.md)

\- \[Experiment Log](results/experiment\_log.md)

\- \[Baseline Audit Script](src/audit\_baseline\_consistency.py)

\- \[Baseline Consistency Results](results/baseline\_consistency\_audit.csv)

\- \[Baseline Partition Audit](results/baseline\_split\_audit.csv)



The repository preserves the original research results alongside the supplementary reproducibility investigation.



