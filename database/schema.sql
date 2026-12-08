-- Smart Canteen Database Schema (MySQL Compatible)
-- Database Name: smart_canteen

CREATE DATABASE IF NOT EXISTS smart_canteen;
USE smart_canteen;

-- 1. Users Table (Supports Students, Admins, Canteen Staff)
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(120) NOT NULL UNIQUE,
    phone VARCHAR(20),
    student_id VARCHAR(50) UNIQUE NULL,
    password_hash VARCHAR(255) NOT NULL,
    role ENUM('student', 'admin', 'staff') NOT NULL DEFAULT 'student',
    wallet_balance DECIMAL(10,2) NOT NULL DEFAULT 500.00,
    dietary_pref VARCHAR(50) DEFAULT 'all',
    avatar_url VARCHAR(255) DEFAULT '/static/images/default-avatar.png',
    pseudo_user_id VARCHAR(36) UNIQUE NULL,
    is_active TINYINT(1) NOT NULL DEFAULT 1,
    archived_at DATETIME NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 2. Food Categories Table
CREATE TABLE IF NOT EXISTS food_categories (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(50) NOT NULL UNIQUE,
    description TEXT,
    icon VARCHAR(50) DEFAULT 'fa-utensils',
    image_url VARCHAR(255),
    display_order INT DEFAULT 0
);

-- 3. Food Items Table
CREATE TABLE IF NOT EXISTS food_items (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    description TEXT,
    category_id INT NOT NULL,
    price DECIMAL(10,2) NOT NULL,
    image_url VARCHAR(255),
    ingredients TEXT,
    is_veg TINYINT(1) NOT NULL DEFAULT 1,
    is_available TINYINT(1) NOT NULL DEFAULT 1,
    stock_quantity INT NOT NULL DEFAULT 50,
    prep_time_minutes INT NOT NULL DEFAULT 10,
    calories INT DEFAULT 250,
    spice_level VARCHAR(20) DEFAULT 'Medium',
    rating DECIMAL(3,2) DEFAULT 4.5,
    total_orders INT DEFAULT 0,
    is_archived TINYINT(1) NOT NULL DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (category_id) REFERENCES food_categories(id) ON DELETE CASCADE
);

-- 4. Orders Table
CREATE TABLE IF NOT EXISTS orders (
    id INT AUTO_INCREMENT PRIMARY KEY,
    order_number VARCHAR(20) NOT NULL UNIQUE,
    order_uuid VARCHAR(36) UNIQUE NULL,
    student_id INT NOT NULL,
    pseudo_user_id VARCHAR(36) NULL,
    total_amount DECIMAL(10,2) NOT NULL,
    discount_amount DECIMAL(10,2) DEFAULT 0.00,
    tax_amount DECIMAL(10,2) DEFAULT 0.00,
    tax_rate_applied DECIMAL(5,4) DEFAULT 0.0500,
    final_amount DECIMAL(10,2) NOT NULL,
    payment_method VARCHAR(30) NOT NULL,
    payment_status VARCHAR(30) NOT NULL DEFAULT 'PENDING',
    order_status VARCHAR(30) NOT NULL DEFAULT 'PLACED',
    estimated_prep_time INT NOT NULL DEFAULT 15,
    pickup_time DATETIME NULL,
    scheduled_pickup_at DATETIME NULL,
    actual_pickup_at DATETIME NULL,
    special_instructions TEXT,
    cancellation_fee DECIMAL(10,2) DEFAULT 0.00,
    refund_amount DECIMAL(10,2) DEFAULT 0.00,
    cancellation_reason TEXT,
    cancelled_at DATETIME NULL,
    is_rescue_order TINYINT(1) DEFAULT 0,
    rescue_offer_id INT NULL,
    collection_pin VARCHAR(20) NULL,
    accepted_at DATETIME NULL,
    preparing_at DATETIME NULL,
    ready_at DATETIME NULL,
    completed_at DATETIME NULL,
    actual_prep_minutes DECIMAL(6,2) NULL,
    total_wait_minutes DECIMAL(6,2) NULL,
    prep_timing_quality VARCHAR(30) DEFAULT 'NONE',
    order_priority VARCHAR(20) DEFAULT 'NORMAL',
    payment_confirmed_at DATETIME NULL,
    payment_failed_at DATETIME NULL,
    payment_failure_reason VARCHAR(255) NULL,
    is_advance_order TINYINT(1) DEFAULT 0,
    advance_slot_label VARCHAR(30) NULL,
    seat_booking_id INT NULL,
    idempotency_key VARCHAR(80) NULL,
    data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
    is_genuine_order TINYINT(1) NOT NULL DEFAULT 1,
    dataset_eligible TINYINT(1) NOT NULL DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES users(id) ON DELETE RESTRICT
);

-- 5. Order Items Table
CREATE TABLE IF NOT EXISTS order_items (
    id INT AUTO_INCREMENT PRIMARY KEY,
    order_id INT NOT NULL,
    food_id INT NOT NULL,
    food_name_snapshot VARCHAR(120) NULL,
    category_id_snapshot INT NULL,
    category_name_snapshot VARCHAR(80) NULL,
    quantity INT NOT NULL DEFAULT 1,
    unit_price DECIMAL(10,2) NOT NULL,
    subtotal DECIMAL(10,2) NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE,
    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE RESTRICT
);

-- 6. Payments Table
CREATE TABLE IF NOT EXISTS payments (
    id INT AUTO_INCREMENT PRIMARY KEY,
    order_id INT NOT NULL,
    student_id INT NOT NULL,
    amount DECIMAL(10,2) NOT NULL,
    payment_method VARCHAR(30) NOT NULL,
    payment_status VARCHAR(30) NOT NULL,
    transaction_type VARCHAR(24) NOT NULL DEFAULT 'CHARGE',
    transaction_ref VARCHAR(100) NOT NULL UNIQUE,
    idempotency_key VARCHAR(80) NULL,
    failure_reason VARCHAR(255) NULL,
    processed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE,
    FOREIGN KEY (student_id) REFERENCES users(id) ON DELETE RESTRICT
);

-- 7. Inventory Table
CREATE TABLE IF NOT EXISTS inventory (
    id INT AUTO_INCREMENT PRIMARY KEY,
    item_name VARCHAR(100) NOT NULL,
    category VARCHAR(50) NOT NULL,
    current_stock DECIMAL(10,2) NOT NULL DEFAULT 0.00,
    unit VARCHAR(20) NOT NULL DEFAULT 'kg',
    min_threshold DECIMAL(10,2) NOT NULL DEFAULT 10.00,
    max_capacity DECIMAL(10,2) NOT NULL DEFAULT 100.00,
    cost_per_unit DECIMAL(10,2) NOT NULL DEFAULT 20.00,
    expiry_days INT DEFAULT 7,
    supplier_lead_days INT DEFAULT 2,
    status VARCHAR(30) DEFAULT 'IN_STOCK',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

-- 8. Inventory Transactions Table
CREATE TABLE IF NOT EXISTS inventory_transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    inventory_id INT NOT NULL,
    order_id INT NULL,
    actor_user_id INT NULL,
    transaction_type VARCHAR(20) NOT NULL,
    quantity DECIMAL(10,2) NOT NULL,
    unit VARCHAR(20) NULL,
    unit_cost DECIMAL(10,2) NULL,
    stock_before DECIMAL(10,2) NULL,
    stock_after DECIMAL(10,2) NULL,
    expiry_batch_date DATE NULL,
    reference_key VARCHAR(120) NULL,
    notes TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (inventory_id) REFERENCES inventory(id) ON DELETE CASCADE
);

-- 9. Seat Tables Table
CREATE TABLE IF NOT EXISTS seat_tables (
    id INT AUTO_INCREMENT PRIMARY KEY,
    table_number VARCHAR(20) NOT NULL UNIQUE,
    capacity INT NOT NULL DEFAULT 4,
    section VARCHAR(50) DEFAULT 'Main Hall',
    is_active TINYINT(1) DEFAULT 1
);

-- 10. Seat Bookings Table
CREATE TABLE IF NOT EXISTS seat_bookings (
    id INT AUTO_INCREMENT PRIMARY KEY,
    booking_code VARCHAR(20) NOT NULL UNIQUE,
    student_id INT NOT NULL,
    pseudo_user_id VARCHAR(36) NULL,
    table_id INT NOT NULL,
    linked_order_id INT NULL,
    guests_count INT NOT NULL DEFAULT 1,
    booking_date DATE NOT NULL,
    time_slot VARCHAR(30) NOT NULL,
    lead_time_minutes INT NULL,
    status VARCHAR(30) NOT NULL DEFAULT 'CONFIRMED',
    checked_in_at DATETIME NULL,
    completed_at DATETIME NULL,
    cancelled_at DATETIME NULL,
    cancellation_reason VARCHAR(255) NULL,
    data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES users(id) ON DELETE RESTRICT,
    FOREIGN KEY (table_id) REFERENCES seat_tables(id) ON DELETE RESTRICT
);

-- 11. Feedback Table
CREATE TABLE IF NOT EXISTS feedback (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT NOT NULL,
    pseudo_user_id VARCHAR(36) NULL,
    order_id INT NULL,
    food_id INT NULL,
    rating INT NOT NULL DEFAULT 5,
    aspect VARCHAR(50) DEFAULT 'General',
    aspects_detected_json TEXT NULL,
    sentiment VARCHAR(20) DEFAULT 'POSITIVE',
    comment TEXT NOT NULL,
    is_verified_purchase TINYINT(1) NOT NULL DEFAULT 0,
    signal_quality VARCHAR(20) NOT NULL DEFAULT 'VALID',
    data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (student_id) REFERENCES users(id) ON DELETE RESTRICT,
    FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE SET NULL
);

-- 12. Notifications Table
CREATE TABLE IF NOT EXISTS notifications (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    title VARCHAR(120) NOT NULL,
    message TEXT NOT NULL,
    type VARCHAR(30) DEFAULT 'info',
    is_read TINYINT(1) DEFAULT 0,
    link VARCHAR(255) NULL,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

-- 13. Coupons Table
CREATE TABLE IF NOT EXISTS coupons (
    id INT AUTO_INCREMENT PRIMARY KEY,
    code VARCHAR(30) NOT NULL UNIQUE,
    discount_percent DECIMAL(5,2) DEFAULT 0.00,
    discount_amount DECIMAL(10,2) DEFAULT 0.00,
    min_order_amount DECIMAL(10,2) DEFAULT 0.00,
    max_discount DECIMAL(10,2) DEFAULT 100.00,
    is_active TINYINT(1) DEFAULT 1,
    expiry_date DATE NOT NULL
);

-- 14. AI Predictions Table
CREATE TABLE IF NOT EXISTS ai_predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    prediction_type VARCHAR(50) NOT NULL,
    target_date DATE NOT NULL,
    payload_json TEXT NOT NULL,
    explanation TEXT,
    model_version VARCHAR(32) DEFAULT '2.0',
    confidence DECIMAL(5,4) DEFAULT 0.8000,
    latency_ms DECIMAL(8,2) DEFAULT 0.00,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 15. Food Rescue Offers Table (Anti-Waste Flash Deals)
CREATE TABLE IF NOT EXISTS food_rescue_offers (
    id INT AUTO_INCREMENT PRIMARY KEY,
    original_order_id INT NULL,
    original_student_id INT NOT NULL,
    food_id INT NOT NULL,
    food_name VARCHAR(120),
    quantity_available INT NOT NULL DEFAULT 1,
    quantity_claimed INT NOT NULL DEFAULT 0,
    original_price DECIMAL(10,2) NOT NULL,
    rescue_price DECIMAL(10,2) NOT NULL,
    discount_percent INT DEFAULT 10,
    offer_status VARCHAR(30) DEFAULT 'AVAILABLE',
    collection_point VARCHAR(120) DEFAULT 'College Canteen Central Counter',
    expires_at DATETIME NOT NULL,
    safety_verified TINYINT(1) DEFAULT 0,
    safety_verified_by INT NULL,
    safety_verified_at DATETIME NULL,
    safety_notes TEXT,
    predicted_claim_prob DECIMAL(5,4) DEFAULT 0.7500,
    recommended_window_minutes INT DEFAULT 45,
    strategy_variant VARCHAR(40) DEFAULT 'adaptive_bayesian',
    source_type VARCHAR(30) DEFAULT 'CANCELLED_PREP',
    food_category_name VARCHAR(80) NULL,
    portion_weight_kg DECIMAL(5,3) DEFAULT 0.350,
    expired_at DATETIME NULL,
    data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (original_order_id) REFERENCES orders(id) ON DELETE CASCADE,
    FOREIGN KEY (original_student_id) REFERENCES users(id) ON DELETE RESTRICT,
    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE RESTRICT
);

-- 16. Academic Calendar Events Table (Holidays, Exams, Campus Fests)
CREATE TABLE IF NOT EXISTS calendar_events (
    id INT AUTO_INCREMENT PRIMARY KEY,
    event_date DATE NOT NULL,
    event_type VARCHAR(30) NOT NULL,
    title VARCHAR(120) NOT NULL,
    impact_multiplier DECIMAL(4,2) DEFAULT 1.00,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 17. Food-to-Ingredient Bill of Materials (BOM) Mapping Table
CREATE TABLE IF NOT EXISTS food_ingredient_map (
    id INT AUTO_INCREMENT PRIMARY KEY,
    food_id INT NOT NULL,
    inventory_id INT NOT NULL,
    quantity_per_unit DECIMAL(8,3) NOT NULL DEFAULT 0.100,
    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE CASCADE,
    FOREIGN KEY (inventory_id) REFERENCES inventory(id) ON DELETE CASCADE
);

-- 18. Independent Crowd Observations Table (Queue / Headcount Audits)
CREATE TABLE IF NOT EXISTS crowd_observations (
    id INT AUTO_INCREMENT PRIMARY KEY,
    observed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    observation_date DATE NULL,
    time_slot VARCHAR(30) NOT NULL,
    observed_headcount INT NOT NULL DEFAULT 0,
    observed_queue_length INT NOT NULL DEFAULT 0,
    observed_level VARCHAR(20) NOT NULL,
    active_counters_open INT DEFAULT 2,
    seating_occupied_count INT NULL,
    estimated_queue_wait_mins DECIMAL(5,2) NULL,
    observation_source VARCHAR(32) DEFAULT 'STAFF_MANUAL',
    observer_id INT NULL,
    observer_pseudo_id VARCHAR(36) NULL,
    notes TEXT,
    data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 19. Student Recommendation Interactions Table (Impressions, Clicks, Cart Adds)
CREATE TABLE IF NOT EXISTS recommendation_interactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT NOT NULL,
    food_id INT NOT NULL,
    event_type VARCHAR(30) NOT NULL,
    context_slot VARCHAR(30) NULL,
    position INT DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 20. Unified AI Decision Support Audit Log
CREATE TABLE IF NOT EXISTS ai_decisions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    decision_key VARCHAR(120) NOT NULL,
    category VARCHAR(40) NOT NULL,
    title VARCHAR(180) NOT NULL,
    recommendation_text TEXT NOT NULL,
    explanation TEXT,
    confidence DECIMAL(5,4) DEFAULT 0.7500,
    source_models VARCHAR(120),
    status VARCHAR(20) NOT NULL DEFAULT 'PENDING',
    reviewed_by INT NULL,
    reviewed_at DATETIME NULL,
    review_notes TEXT,
    outcome_notes TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- 21. Food Rescue Claims Audit Table
CREATE TABLE IF NOT EXISTS food_rescue_claims (
    id INT AUTO_INCREMENT PRIMARY KEY,
    rescue_offer_id INT NOT NULL,
    claim_order_id INT NOT NULL UNIQUE,
    claimer_student_id INT NOT NULL,
    claimer_pseudo_id VARCHAR(36) NULL,
    quantity_claimed INT NOT NULL DEFAULT 1,
    unit_rescue_price DECIMAL(10,2) NOT NULL,
    total_paid DECIMAL(10,2) NOT NULL,
    claim_status VARCHAR(24) NOT NULL DEFAULT 'CLAIMED',
    claimed_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    picked_up_at DATETIME NULL,
    cancelled_at DATETIME NULL,
    measured_waste_avoided_kg DECIMAL(6,3) DEFAULT 0.000,
    data_origin VARCHAR(32) NOT NULL DEFAULT 'PRODUCTION',
    FOREIGN KEY (rescue_offer_id) REFERENCES food_rescue_offers(id) ON DELETE CASCADE,
    FOREIGN KEY (claim_order_id) REFERENCES orders(id) ON DELETE CASCADE,
    FOREIGN KEY (claimer_student_id) REFERENCES users(id) ON DELETE RESTRICT
);

-- 22. Prepared Menu Stock Audit Ledger Table
CREATE TABLE IF NOT EXISTS menu_stock_transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    food_id INT NOT NULL,
    transaction_type VARCHAR(30) NOT NULL,
    qty_delta INT NOT NULL,
    stock_before INT NULL,
    stock_after INT NULL,
    order_id INT NULL,
    actor_user_id INT NULL,
    reference_key VARCHAR(120) NULL,
    notes TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (food_id) REFERENCES food_items(id) ON DELETE RESTRICT
);

-- Indexes for lightning fast queries
CREATE INDEX idx_orders_student ON orders(student_id);
CREATE INDEX idx_orders_status ON orders(order_status);
CREATE INDEX idx_orders_created ON orders(created_at);
CREATE INDEX idx_orders_genuine_status ON orders(is_genuine_order, order_status, payment_status);
CREATE INDEX idx_orders_origin ON orders(data_origin);
CREATE INDEX idx_food_category ON food_items(category_id);
CREATE INDEX idx_seat_bookings_date_slot ON seat_bookings(booking_date, time_slot);
CREATE INDEX idx_feedback_sentiment ON feedback(sentiment);
CREATE INDEX idx_feedback_food ON feedback(food_id);
CREATE INDEX idx_rescue_offers_status ON food_rescue_offers(offer_status);
CREATE INDEX idx_rescue_claims_offer ON food_rescue_claims(rescue_offer_id);
CREATE INDEX idx_menu_stock_food ON menu_stock_transactions(food_id);
CREATE INDEX idx_crowd_obs_at ON crowd_observations(observed_at);
CREATE INDEX idx_rec_int_uf ON recommendation_interactions(student_id, food_id);
CREATE INDEX idx_ai_dec_status ON ai_decisions(status);
CREATE INDEX idx_order_items_order ON order_items(order_id);
CREATE INDEX idx_order_items_food ON order_items(food_id);
CREATE INDEX idx_notifications_user_read ON notifications(user_id, is_read);
CREATE INDEX idx_payments_order ON payments(order_id);
CREATE INDEX idx_feedback_order ON feedback(order_id);
CREATE INDEX idx_food_ing_map_food ON food_ingredient_map(food_id);
CREATE UNIQUE INDEX idx_orders_idempotency ON orders(idempotency_key);
CREATE UNIQUE INDEX idx_orders_uuid ON orders(order_uuid);
CREATE UNIQUE INDEX idx_users_pseudo_id ON users(pseudo_user_id);
CREATE UNIQUE INDEX idx_payments_idempotency ON payments(idempotency_key);
