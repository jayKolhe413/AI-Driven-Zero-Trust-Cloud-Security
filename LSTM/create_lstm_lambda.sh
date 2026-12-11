#!/bin/bash

AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
AWS_REGION="us-east-2"
REPO_NAME="zta-lstm-inference"
IMAGE_TAG="latest"
IMAGE_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/${REPO_NAME}:${IMAGE_TAG}"
ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/zta-lstm-lambda-role"

aws lambda create-function \
    --function-name    zta-lstm-inference \
    --package-type     Image \
    --code             ImageUri=${IMAGE_URI} \
    --role             ${ROLE_ARN} \
    --memory-size      3008 \
    --timeout          60 \
    --environment      "Variables={
        DYNAMODB_TABLE=UserBehaviourProfiles,
        ALERT_SNS_TOPIC_ARN=arn:aws:sns:${AWS_REGION}:${AWS_ACCOUNT_ID}:zta-alerts,
        MIN_SEQ_LEN=10,
        ALERT_COMBINED_RISK=0.75
    }" \
    --region ${AWS_REGION}
