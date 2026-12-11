# 1. Set variables
AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
AWS_REGION="us-east-2" 
REPO_NAME="zta-lstm-inference"
IMAGE_TAG="latest"

# THIS IS THE KEY: Clean the URI format
REGISTRY_URL="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${REGISTRY_URL}/${REPO_NAME}:${IMAGE_TAG}"

# 2. Create the Repo (If it doesn't exist)
aws ecr create-repository --repository-name ${REPO_NAME} --region ${AWS_REGION}

# 3. LOG IN TO DOCKER (The part you asked about)
aws ecr get-login-password --region ${AWS_REGION} | docker login --username AWS --password-stdin ${REGISTRY_URL}

# 4. Build and Push
docker build --platform linux/amd64 -t ${REPO_NAME} .
docker tag ${REPO_NAME}:latest ${IMAGE_URI}
docker push ${IMAGE_URI}

echo "Done! Image is now at: ${IMAGE_URI}"
