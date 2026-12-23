terraform {
  required_version = ">= 1.10"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }

  # Created once by hand, because Terraform can't store its state in a bucket it hasn't made yet.
  # See README.md, step 2.
  backend "gcs" {
    bucket = "tenderlens-518613-tfstate"
    prefix = "infra"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region

  # The Budgets API bills its quota to a project. Without these it refuses personal credentials.
  user_project_override = true
  billing_project       = var.project_id
}
