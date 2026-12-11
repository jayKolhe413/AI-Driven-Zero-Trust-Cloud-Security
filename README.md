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

## Research

The project is based on the research paper:

**AI-Driven Behavioural Anomaly Detection in Zero Trust Cloud Security**

The research investigates a decoupled two-layer anomaly detection architecture designed to balance detection accuracy with low-latency access verification.
