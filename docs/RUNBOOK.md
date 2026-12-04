# Runbook

## Reproduce the data and pipeline
```bash
pip install -r requirements.txt dvc-s3 flask prometheus-client bentoml==1.4.40
dvc pull -r dagshub-s3 data/raw/pems04.npz.dvc      # needs a DagsHub token in .dvc/config.local
python -m mlflow server --host 127.0.0.1 --port 5000  # second terminal
dvc repro                                             # validate, split, normalize, sequences, train, evaluate
```
`dvc repro` retrains the model and overwrites `artifacts/random_forest.joblib`. Do not run it where the deployed model must stay unchanged.

## Quality gate
`python -m src.models.evaluate` writes `reports/quality_gate.json` and exits with an error if any rule fails (maximum test MAE, beats persistence by 5 percent, no more than 2 percent worse than the deployed model). `deploy.yml` reads the same file from S3 and refuses to build an image for a model that did not pass.

## Register a model
```bash
python -m src.models.tune        # compares candidates on the validation set
python -m src.models.register    # refuses unless the gate passed for this exact model file
```

## Deploy and roll back
Deploy: push to `main`, the `Deploy` workflow builds `<commit>-<model version>` and sends it to the EC2 server through SSM.
Rollback: GitHub, Actions, Deploy, Run workflow, enter an earlier image tag (for example `0e325d1-7dd397ca362b`). The server script also rolls back by itself when the new container fails its health check.

## Airflow
`bash scripts/start_airflow.sh`, then trigger `traffic_flow_ml_pipeline`. Parameters: `simulate_drift`, `force_retrain`, `sample_size`, `engine` (`local` or `kubeflow`). Candidates are written to `artifacts/candidate/` and never replace the deployed model.

## Kubernetes
`bash scripts/k8s_setup.sh`, then `bash scripts/k8s_demo.sh balance|kill|restart`.

## Kubeflow
`bash scripts/kubeflow_setup.sh`, then `kubectl -n kubeflow port-forward svc/ml-pipeline-ui 8081:80` and `~/kfp-venv/bin/python kubeflow/run_pipeline.py --wait`.

## Merge conflict demonstration (including a .dvc file)
```bash
git checkout -b conflict-a && echo "# note a" >> data/raw/pems04.npz.dvc && git commit -am "edit on a"
git checkout main && git checkout -b conflict-b && echo "# note b" >> data/raw/pems04.npz.dvc && git commit -am "edit on b"
git merge conflict-a        # conflict in the .dvc file
```
Resolve by keeping the line with the correct `md5`, run `dvc status` to confirm the data matches, then commit. Delete both branches afterwards. A conflict in a `.dvc` file is resolved by choosing the version whose `md5` is the data you intend to keep, then running `dvc checkout`.

## Clean up AWS after the evaluation
1. Stop, then terminate the EC2 instance `traffic-api-server`, and delete its volume if it remains (EC2, Volumes).
2. Empty and delete the S3 bucket `traffic-flow-mlops-urwa`.
3. Delete the ECR repository `traffic-api`.
4. Delete the CloudWatch log group `/traffic-api`, the alarm and the SNS topic `traffic-alerts`.
5. Delete the IAM roles `traffic-ec2-role` and `traffic-github-deploy-role`, and the OIDC provider.
6. Keep the budget alert until the bill for the month is final.
