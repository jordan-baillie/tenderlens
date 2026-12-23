output "data_bucket" {
  value = "gs://${google_storage_bucket.data.name}"
}

output "service_url" {
  value = var.image == "" ? null : google_cloud_run_v2_service.extractor[0].uri
}
