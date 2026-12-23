resource "google_service_account" "extractor" {
  account_id   = "tenderlens-extractor"
  display_name = "Runs the extraction service"

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "extractor_data" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectUser"
  member = google_service_account.extractor.member
}

resource "google_secret_manager_secret_iam_member" "extractor_key" {
  secret_id = google_secret_manager_secret.anthropic.id
  role      = "roles/secretmanager.secretAccessor"
  member    = google_service_account.extractor.member
}

resource "google_project_iam_member" "extractor_traces" {
  for_each = toset(["roles/telemetry.tracesWriter", "roles/serviceusage.serviceUsageConsumer"])
  project  = var.project_id
  role     = each.key
  member   = google_service_account.extractor.member
}

# Private: nothing grants allUsers, so every request needs a Google identity with run.invoker
# (the project owner has it).
resource "google_cloud_run_v2_service" "extractor" {
  count = var.image == "" ? 0 : 1

  name                = "tenderlens-extractor"
  location            = var.region
  deletion_protection = false

  template {
    service_account                  = google_service_account.extractor.email
    execution_environment            = "EXECUTION_ENVIRONMENT_GEN2" # needed for the bucket mount
    timeout                          = "3600s"
    max_instance_request_concurrency = 1

    # The hard limit on compute cost: nothing runs when idle, and never more than one at a time.
    scaling {
      min_instance_count = 0
      max_instance_count = 1
    }

    containers {
      image = var.image

      resources {
        limits = {
          cpu    = "1"
          memory = "4Gi"
        }
        cpu_idle          = true # billed only while handling a request
        startup_cpu_boost = true
      }

      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "MAX_COST_USD"
        value = tostring(var.max_cost_usd)
      }
      env {
        name = "ANTHROPIC_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.anthropic.secret_id
            version = "latest"
          }
        }
      }

      volume_mounts {
        name       = "data"
        mount_path = "/data"
      }
    }

    volumes {
      name = "data"
      gcs {
        bucket        = google_storage_bucket.data.name
        read_only     = false
        mount_options = ["uid=1001", "gid=1001"] # the image runs as this user, not root
      }
    }
  }

  depends_on = [
    google_storage_bucket_iam_member.extractor_data,
    google_secret_manager_secret_iam_member.extractor_key,
  ]
}
