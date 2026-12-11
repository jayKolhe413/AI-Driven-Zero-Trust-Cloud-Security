# AI-Driven Zero Trust Cloud Security

An AI-powered behavioural anomaly detection framework for strengthening Zero Trust Architecture (ZTA) in cloud environments using AWS.

## Overview

Traditional cloud security systems rely heavily on static Identity and Access Management (IAM) policies, which can leave cloud infrastructure vulnerable to credential misuse, privilege escalation and suspicious user activities.

This research project proposes an AI-driven behavioural anomaly detection system that integrates machine learning with AWS Zero Trust Architecture to continuously evaluate user behaviour and dynamically adjust access permissions based on security risk.

## Key Components

- **Isolation Forest:** Real-time, per-event anomaly detection.
- **LSTM:** Deep sequential behavioural analysis.
- **Bidirectional LSTM (BiLSTM):** Supervised classification of normal and anomalous user behaviour.
- **User Embeddings:** Personalised behavioural baselines for individual users.
- **Dynamic IAM Enforcement:** Risk-based access control and permission adjustment.
- **Synthetic Dataset Generation:** C++-based probabilistic finite-state machine for generating behavioural sequences.

## Technology Stack

- Python
- C++
- TensorFlow
- Scikit-learn
- AWS Lambda
- AWS S3
- Amazon DynamoDB
- AWS CloudTrail
- Amazon ECR
- AWS EventBridge
- AWS IAM

## Research Publication

This project is based on our research work:

**AI-Driven Behavioural Anomaly Detection in Zero Trust Cloud Security**

The research proposes a two-layer behavioural anomaly detection architecture combining real-time Isolation Forest scoring with asynchronous BiLSTM-based sequence classification to strengthen Zero Trust security in AWS environments.

**Research Paper:** [Read the Full Research Paper (PDF)](research/AI_Driven_Zero_Trust_Cloud_Security.pdf)

### Research Highlights

- Two-layer behavioural anomaly detection architecture.
- Real-time anomaly scoring using Isolation Forest.
- BiLSTM-based sequential behavioural classification with per-user embeddings.
- Dynamic AWS IAM policy enforcement using composite trust scores.
- Experimental evaluation demonstrating improved anomaly detection performance.
