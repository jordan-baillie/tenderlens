data "google_project" "this" {
  project_id = var.project_id
}

# Everything else waits for this (see google_project_service.apis), so nothing that can cost money
# exists before the alert does. Emails go to the billing account's admins.
resource "google_billing_budget" "monthly" {
  billing_account = var.billing_account
  display_name    = "TenderLens monthly"

  budget_filter {
    projects = ["projects/${data.google_project.this.number}"]
    # Count usage before credits. Otherwise free trial credit hides the spend until it runs out.
    credit_types_treatment = "EXCLUDE_ALL_CREDITS"
  }

  amount {
    specified_amount {
      units = tostring(var.monthly_budget)
    }
  }

  threshold_rules {
    threshold_percent = 0.25
  }
  threshold_rules {
    threshold_percent = 0.5
  }
  threshold_rules {
    threshold_percent = 1.0
  }
  threshold_rules {
    threshold_percent = 1.0
    spend_basis       = "FORECASTED_SPEND"
  }
}
