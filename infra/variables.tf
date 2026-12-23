variable "project_id" {
  type    = string
  default = "tenderlens-518613"
}

variable "region" {
  description = "Sydney, so the private tender documents stay in Australia."
  type        = string
  default     = "australia-southeast1"
}

variable "billing_account" {
  description = "Billing account ID, like 012345-6789AB-CDEF01. Not a secret, but keep it out of the repo."
  type        = string
}

variable "monthly_budget" {
  description = "Alert level per month, in the billing account's own currency. This warns, it doesn't stop spending."
  type        = number
  default     = 20
}

variable "image" {
  description = "Image to deploy. Leave empty until one is built and the API key is stored; no service is made without it."
  type        = string
  default     = ""
}

variable "max_cost_usd" {
  description = "The service refuses an extraction whose estimated model cost is above this."
  type        = number
  default     = 1
}
