"""
Synthetic E-commerce Dataset Generation Script
==============================================
This script creates 'ecommerce_orders.csv' (~10,000 rows) with intentional traps 
for data science pipeline testing.

Traps and Leakage Points (Answer Key):
--------------------------------------
1. **Customer-level leakage**: Customers appear in multiple rows. If you randomly split 
   rows into train/test (row-based split), the same customer's orders can appear in 
   both sets, leaking future/past order information. A proper split should be by 
   `customer_id` (group-based split).

2. **Target leakage column**: `customer_support_ticket_after_order` is heavily 
   correlated with `is_returned` (returns trigger support tickets). Using this feature 
   before the target is known (i.e., at prediction time) would cheat. It must be 
   excluded or carefully handled in a temporal/sequential setup.

3. **Future information column**: `orders_before_this_one` is computed using only 
   orders that occurred **strictly before** the current order. If you calculate a 
   lifetime order count or a static total for the customer, you introduce leakage 
   from future orders. The column must be computed point-in-time.

4. **Computed per-row column**: `customer_tenure_days_at_order` is the difference 
   between the current `order_date` and the customer's fixed `signup_date`. It must 
   be calculated per row, not as a single static customer-level feature.

5. **Missing values**: `country` and `device_type` contain ~3% missing values each. 
   Imputation or handling is required.

6. **Duplicate rows**: 5â€“10 exact duplicate order rows exist. These may cause 
   data leakage if not removed before model training.

Note: All other columns are clean (no encoding issues, consistent casing).
"""

import numpy as np
import pandas as pd

# Set seed for reproducibility
np.random.seed(42)

# ---------------------------------------------------------------------
# 1. Generate customers
# ---------------------------------------------------------------------
num_customers = 2500
customer_ids = [f'CUST{str(i).zfill(4)}' for i in range(1, num_customers + 1)]

# signup_date: between 2021-01-01 and 2022-12-31 (all before order window)
signup_start = pd.Timestamp('2021-01-01')
signup_end   = pd.Timestamp('2022-12-31')
signup_dates = pd.to_datetime(
    np.random.choice(pd.date_range(signup_start, signup_end), size=num_customers)
)

# Customer age (constant per customer)
ages = np.random.normal(40, 15, num_customers).astype(int)
ages = np.clip(ages, 18, 80)

customers_df = pd.DataFrame({
    'customer_id': customer_ids,
    'signup_date': signup_dates,
    'customer_age': ages
})

# ---------------------------------------------------------------------
# 2. Number of orders per customer (avg ~4, min 1)
# ---------------------------------------------------------------------
order_counts = np.random.poisson(3, num_customers) + 1
order_counts = np.clip(order_counts, 1, 20)
total_orders = order_counts.sum()
print(f"Total orders before duplicates: {total_orders}")

# ---------------------------------------------------------------------
# 3. Order dates with seasonality and weekend effect
# ---------------------------------------------------------------------
order_start = pd.Timestamp('2023-01-01')
order_end   = pd.Timestamp('2024-12-31')
date_range = pd.date_range(order_start, order_end)

# Month weights (Nov-Dec spike)
month_weights = {
    1: 0.07, 2: 0.06, 3: 0.07, 4: 0.08, 5: 0.08, 6: 0.08,
    7: 0.08, 8: 0.08, 9: 0.08, 10: 0.09, 11: 0.13, 12: 0.12
}
# Weekend boost (1.2x)
day_weights = np.array([
    month_weights[d.month] * (1.2 if d.weekday() >= 5 else 1.0)
    for d in date_range
])
day_probs = day_weights / day_weights.sum()

# Sample order dates for each customer
order_dates_list = []
for cnt in order_counts:
    sampled = np.random.choice(date_range, size=cnt, replace=True, p=day_probs)
    order_dates_list.extend(sampled)

order_dates = pd.to_datetime(order_dates_list)
customer_ids_repeated = np.repeat(customers_df['customer_id'].values, order_counts)

# Initial orders dataframe
orders = pd.DataFrame({
    'customer_id': customer_ids_repeated,
    'order_date': order_dates
})

# Merge customer info
orders = orders.merge(customers_df, on='customer_id', how='left')
orders['signup_date'] = pd.to_datetime(orders['signup_date'])

# ---------------------------------------------------------------------
# 4. Point-in-time computed columns
# ---------------------------------------------------------------------
# Tenure days at order
orders['customer_tenure_days_at_order'] = (
    orders['order_date'] - orders['signup_date']
).dt.days

# Orders strictly before this one (per customer, based on order date)
orders = orders.sort_values(['customer_id', 'order_date']).reset_index(drop=True)

def compute_orders_before(group):
    dates = group['order_date']
    return dates.apply(lambda d: (dates < d).sum())

orders['orders_before_this_one'] = (
    orders.groupby('customer_id', group_keys=False)
          .apply(compute_orders_before)
          .values
)

# Add unique order_id
orders = orders.reset_index(drop=True)
orders['order_id'] = [f'ORD{str(i+1).zfill(5)}' for i in range(len(orders))]

n = len(orders)

# ---------------------------------------------------------------------
# 5. Generate per-order attributes
# ---------------------------------------------------------------------
# Product category (15 values, uneven frequencies)
categories = [
    'Electronics', 'Clothing', 'Home & Kitchen', 'Books', 'Sports',
    'Beauty', 'Toys', 'Food', 'Automotive', 'Garden',
    'Office', 'Pet Supplies', 'Music', 'Jewelry', 'Other'
]
cat_probs = np.array([
    0.20, 0.15, 0.12, 0.10, 0.08,
    0.07, 0.06, 0.05, 0.04, 0.03,
    0.02, 0.02, 0.015, 0.015, 0.03
])
cat_probs /= cat_probs.sum()

orders['product_category'] = np.random.choice(categories, size=n, p=cat_probs)

# Payment method (5 values)
payment_methods = ['credit_card', 'debit_card', 'paypal', 'bank_transfer', 'cash_on_delivery']
payment_probs = [0.40, 0.25, 0.20, 0.10, 0.05]
orders['payment_method'] = np.random.choice(payment_methods, size=n, p=payment_probs)

# Country (25 values, concentrated with long tail)
countries = [
    'United States', 'United Kingdom', 'Canada', 'Australia', 'Germany',
    'France', 'India', 'Brazil', 'Japan', 'Italy',
    'Spain', 'Netherlands', 'Mexico', 'Sweden', 'Switzerland',
    'South Korea', 'Argentina', 'Turkey', 'Saudi Arabia', 'Nigeria',
    'Poland', 'Belgium', 'Norway', 'Denmark', 'Ireland'
]
country_probs = np.array([
    0.30, 0.15, 0.10, 0.08, 0.07,
    0.06, 0.05, 0.03, 0.02, 0.02,
    0.02, 0.015, 0.015, 0.01, 0.01,
    0.01, 0.002, 0.002, 0.002, 0.002,
    0.003, 0.002, 0.002, 0.002, 0.002
])
country_probs /= country_probs.sum()
orders['country'] = np.random.choice(countries, size=n, p=country_probs)

# Marketing channel (6 values)
marketing_channels = ['organic', 'paid_search', 'email', 'social', 'referral', 'direct']
mkt_probs = [0.30, 0.25, 0.15, 0.15, 0.10, 0.05]
orders['marketing_channel'] = np.random.choice(marketing_channels, size=n, p=mkt_probs)

# Device type (3 values)
devices = ['mobile', 'desktop', 'tablet']
device_probs = [0.50, 0.40, 0.10]
orders['device_type'] = np.random.choice(devices, size=n, p=device_probs)

# Unit price (right-skewed, log-normal)
unit_price = np.round(np.random.lognormal(mean=3.0, sigma=0.8, size=n), 2)
unit_price = np.clip(unit_price, 1.0, None)
orders['unit_price'] = unit_price

# Quantity (mostly 1-2, sometimes larger)
qty_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
qty_probs  = np.array([0.6, 0.25, 0.08, 0.03, 0.02,
                       0.01, 0.005, 0.003, 0.001, 0.001])
qty_probs /= qty_probs.sum()
orders['quantity'] = np.random.choice(qty_values, size=n, p=qty_probs)

# Discount percentage (mostly 0 or small)
disc_values = [0, 5, 10, 15, 20, 25, 30, 40, 50, 70, 90]
disc_probs  = np.array([0.60, 0.15, 0.10, 0.05, 0.04,
                        0.02, 0.015, 0.01, 0.005, 0.003, 0.002])
disc_probs /= disc_probs.sum()
orders['discount_pct'] = np.random.choice(disc_values, size=n, p=disc_probs)

# Shipping cost (correlated with country)
base_shipping = {
    'United States': 5.0, 'United Kingdom': 4.0, 'Canada': 6.0,
    'Australia': 8.0, 'Germany': 5.0, 'France': 5.0,
    'India': 7.0, 'Brazil': 10.0, 'Japan': 6.0, 'Italy': 5.0,
    'Spain': 5.0, 'Netherlands': 5.0, 'Mexico': 9.0, 'Sweden': 6.0,
    'Switzerland': 7.0, 'South Korea': 6.0, 'Argentina': 12.0,
    'Turkey': 9.0, 'Saudi Arabia': 12.0, 'Nigeria': 14.0,
    'Poland': 6.0, 'Belgium': 5.0, 'Norway': 7.0, 'Denmark': 6.0,
    'Ireland': 5.0
}
orders['shipping_cost'] = orders['country'].map(base_shipping)
# Add slight noise
noise = np.random.uniform(-0.2, 0.2, size=n)
orders['shipping_cost'] = np.round(orders['shipping_cost'] * (1 + noise), 2)

# ---------------------------------------------------------------------
# 6. Target variable: is_returned (~15% positive, with realistic drivers)
# ---------------------------------------------------------------------
# Effects
cat_return_effect = {
    'Electronics': 0.5, 'Clothing': 0.8, 'Home & Kitchen': 0.3,
    'Books': -0.2, 'Sports': 0.1, 'Beauty': 0.2, 'Toys': 0.0,
    'Food': -0.5, 'Automotive': 0.2, 'Garden': -0.1,
    'Office': -0.2, 'Pet Supplies': 0.0, 'Music': 0.1,
    'Jewelry': 0.3, 'Other': 0.0
}
pay_return_effect = {
    'credit_card': 0.0, 'debit_card': 0.1, 'paypal': -0.1,
    'bank_transfer': -0.2, 'cash_on_delivery': -0.5
}
age_centered = orders['customer_age'] - 40

logit = (
    -2.0  # intercept tuned for ~15% return rate
    + 0.03 * orders['discount_pct']
    + orders['product_category'].map(cat_return_effect)
    + orders['payment_method'].map(pay_return_effect)
    - 0.01 * age_centered
)
prob_return = 1 / (1 + np.exp(-logit))
orders['is_returned'] = np.random.binomial(1, prob_return)

print(f"Return rate: {orders['is_returned'].mean():.2%}")

# ---------------------------------------------------------------------
# 7. Return-related columns (populated only when is_returned == 1)
# ---------------------------------------------------------------------
return_mask = orders['is_returned'] == 1
n_returns = return_mask.sum()

# return_reason
reasons = ['wrong_size', 'not_as_described', 'defective', 'changed_mind']
reason_probs = [0.40, 0.25, 0.20, 0.15]
orders['return_reason'] = None
orders.loc[return_mask, 'return_reason'] = np.random.choice(
    reasons, size=n_returns, p=reason_probs
)

# refund_amount: exactly item_total for simplicity
orders['refund_amount'] = np.nan
item_total = (
    orders['unit_price'] * orders['quantity'] * (1 - orders['discount_pct'] / 100)
)
orders.loc[return_mask, 'refund_amount'] = np.round(item_total[return_mask], 2)

# Customer support ticket (strong correlation with returns â€“ leakage trap)
orders['customer_support_ticket_after_order'] = 0
orders.loc[return_mask, 'customer_support_ticket_after_order'] = np.random.binomial(
    1, 0.95, n_returns
)
non_return_mask = ~return_mask
orders.loc[non_return_mask, 'customer_support_ticket_after_order'] = np.random.binomial(
    1, 0.05, non_return_mask.sum()
)

# ---------------------------------------------------------------------
# 8. Introduce missing values (country and device_type only)
# ---------------------------------------------------------------------
missing_rate = 0.03
missing_country = np.random.random(n) < missing_rate
missing_device  = np.random.random(n) < missing_rate
orders.loc[missing_country, 'country'] = np.nan
orders.loc[missing_device, 'device_type'] = np.nan

# ---------------------------------------------------------------------
# 9. Inject 5â€“10 exact duplicate rows
# ---------------------------------------------------------------------
num_dups = np.random.randint(5, 11)
dup_indices = np.random.choice(orders.index, size=num_dups, replace=False)
duplicates = orders.loc[dup_indices].copy()
orders = pd.concat([orders, duplicates], ignore_index=True)

# ---------------------------------------------------------------------
# 10. Finalize columns and save CSV
# ---------------------------------------------------------------------
final_columns = [
    'customer_id', 'order_id', 'order_date', 'signup_date',
    'product_category', 'payment_method', 'country', 'marketing_channel',
    'device_type', 'unit_price', 'quantity', 'discount_pct',
    'shipping_cost', 'customer_age', 'customer_tenure_days_at_order',
    'orders_before_this_one', 'is_returned', 'return_reason',
    'refund_amount', 'customer_support_ticket_after_order'
]

orders[final_columns].to_csv('ecommerce_orders.csv', index=False)
print("Dataset saved as 'ecommerce_orders.csv'")
