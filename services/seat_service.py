import datetime
import secrets
import threading
from typing import List, Dict, Any, Optional
from flask import g
from database.db import query_db, execute_db, db_transaction, ensure_user_pseudo_id
from utils.logger import get_logger

logger = get_logger("mealpe.seats")


class SeatService:
    """
    Manages Canteen Table Layout, Visual 2D Floor Plan, Group Seat Allocation,
    and Transactional + DB-Constraint Conflict Prevention.
    """

    AVAILABLE_TIME_SLOTS = [
        "08:30 - 09:00", "09:00 - 09:30", "09:30 - 10:00", "10:00 - 10:30",
        "12:00 - 12:30", "12:30 - 01:00", "01:00 - 01:30", "01:30 - 02:00",
        "02:00 - 02:30", "04:30 - 05:00", "05:00 - 05:30", "05:30 - 06:00",
    ]
    _SLOT_ALIASES = {
        "12:30 - 13:00": "12:30 - 01:00",
        "13:00 - 13:30": "01:00 - 01:30",
        "13:30 - 14:00": "01:30 - 02:00",
        "14:00 - 14:30": "02:00 - 02:30",
        "16:30 - 17:00": "04:30 - 05:00",
        "17:00 - 17:30": "05:00 - 05:30",
        "17:30 - 18:00": "05:30 - 06:00",
    }
    _booking_lock = threading.RLock()

    @classmethod
    def _normalize_slot(cls, time_slot: Optional[str]) -> Optional[str]:
        s = str(time_slot or "").strip()
        s = cls._SLOT_ALIASES.get(s, s)
        return s if s in cls.AVAILABLE_TIME_SLOTS else None

    def get_table_layout_with_status(self, booking_date: str, time_slot: str, current_user_id: Optional[int] = None) -> Dict[str, Any]:
        """Returns full 2D layout grouped by section with live availability status."""
        norm_slot = self._normalize_slot(time_slot)
        if not norm_slot:
            norm_slot = self.AVAILABLE_TIME_SLOTS[4]
        time_slot = norm_slot
        try:
            datetime.date.fromisoformat(str(booking_date)[:10])
        except ValueError:
            booking_date = datetime.date.today().strftime("%Y-%m-%d")

        tables = query_db("SELECT * FROM seat_tables WHERE is_active = 1 ORDER BY table_number ASC") or []
        active_bookings = query_db("""
            SELECT id, booking_code, student_id, table_id, guests_count, booking_date, time_slot, status
            FROM seat_bookings
            WHERE booking_date = %s AND time_slot = %s AND status = 'CONFIRMED'
        """, (booking_date, time_slot)) or []

        booking_by_table = {b["table_id"]: b for b in active_bookings}

        sections = {}
        total_seats = 0
        occupied_seats = 0

        for table in tables:
            tid = table["id"]
            cap = table["capacity"]
            sec = table["section"]
            total_seats += cap

            if tid in booking_by_table:
                b = booking_by_table[tid]
                occupied_seats += cap
                if current_user_id and b["student_id"] == current_user_id:
                    status = "my_booking"
                    booking_info = b
                else:
                    status = "booked"
                    booking_info = None
            else:
                status = "available"
                booking_info = None

            table_obj = {**table, "status": status, "booking_info": booking_info}
            sections.setdefault(sec, []).append(table_obj)

        available_seats = total_seats - occupied_seats
        occupancy_rate = round((occupied_seats / total_seats * 100) if total_seats > 0 else 0, 1)

        return {
            "booking_date": booking_date,
            "time_slot": time_slot,
            "sections": sections,
            "total_tables": len(tables),
            "total_seats": total_seats,
            "available_seats": available_seats,
            "occupied_seats": occupied_seats,
            "occupancy_rate": occupancy_rate,
            "time_slots": self.AVAILABLE_TIME_SLOTS,
        }

    def book_seat(
        self,
        student_id: int,
        table_id: int,
        booking_date: str,
        time_slot: str,
        guests_count: int = 1,
        linked_order_id: Optional[int] = None,
        data_origin: str = "PRODUCTION",
    ) -> Dict[str, Any]:
        """Atomically reserves a table with strict input validation, lead-time logging & double-booking prevention."""
        try:
            b_date = datetime.date.fromisoformat(str(booking_date).strip()[:10])
        except ValueError:
            raise ValueError("Invalid reservation date format; expected YYYY-MM-DD.")
        if b_date < datetime.date.today():
            raise ValueError("Reservations cannot be created for past dates.")
        norm_slot = self._normalize_slot(time_slot)
        if not norm_slot:
            raise ValueError("Invalid dining time slot selected.")
        time_slot = norm_slot

        try:
            guests = int(guests_count)
        except (TypeError, ValueError):
            raise ValueError("Invalid guest count.")
        if guests < 1 or guests > 20:
            raise ValueError("Guest count must be at least 1.")

        norm_date = b_date.strftime("%Y-%m-%d")
        now = datetime.datetime.now()
        lead_mins = None
        try:
            start_hm = time_slot.split("-")[0].strip()
            hr, mn = [int(x) for x in start_hm.split(":")]
            if hr < 8:
                hr += 12
            slot_dt = datetime.datetime(b_date.year, b_date.month, b_date.day, hr, mn)
            lead_mins = max(0, int((slot_dt - now).total_seconds() // 60))
        except Exception:
            lead_mins = 0
        origin = str(data_origin or "PRODUCTION").strip().upper()[:32]

        with self._booking_lock, db_transaction():
            backend = getattr(g, "db_backend", "sqlite")
            for_update = " FOR UPDATE" if backend in ("postgres", "mysql") else ""
            table = query_db(f"SELECT * FROM seat_tables WHERE id = %s AND is_active = 1{for_update}", (table_id,), one=True)
            if not table:
                raise ValueError("Invalid table selected.")

            if guests > table["capacity"]:
                raise ValueError(f"Table {table['table_number']} only accommodates up to {table['capacity']} guests.")

            existing = query_db("""
                SELECT id FROM seat_bookings
                WHERE table_id = %s AND booking_date = %s AND time_slot = %s AND status = 'CONFIRMED'
            """, (table_id, norm_date, time_slot), one=True)
            if existing:
                raise ValueError(f"Table {table['table_number']} has already been booked for {time_slot} on {norm_date}.")

            student_conflict = query_db("""
                SELECT table_id FROM seat_bookings
                WHERE student_id = %s AND booking_date = %s AND time_slot = %s AND status = 'CONFIRMED'
            """, (student_id, norm_date, time_slot), one=True)
            if student_conflict:
                raise ValueError(f"You already have Table {student_conflict['table_id']} reserved for {time_slot}.")

            pseudo_uid = ensure_user_pseudo_id(int(student_id))
            booking_code = f"SEAT-{secrets.token_hex(3).upper()}"
            try:
                booking_id = execute_db("""
                    INSERT INTO seat_bookings
                    (booking_code, student_id, pseudo_user_id, table_id, linked_order_id, guests_count,
                     booking_date, time_slot, lead_time_minutes, status, data_origin, created_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'CONFIRMED', %s, NOW())
                """, (
                    booking_code,
                    student_id,
                    pseudo_uid,
                    table_id,
                    int(linked_order_id) if linked_order_id else None,
                    guests,
                    norm_date,
                    time_slot,
                    lead_mins,
                    origin,
                ))
            except Exception as exc:
                err_l = str(exc).lower()
                if "unique" in err_l or "duplicate" in err_l:
                    raise ValueError(f"Table {table['table_number']} or time slot conflict detected; please pick another table.")
                raise

            execute_db("""
                INSERT INTO notifications (user_id, title, message, type, link, created_at)
                VALUES (%s, %s, %s, 'seat', %s, NOW())
            """, (
                student_id,
                f"Seat Confirmed: {table['table_number']}",
                f"Table {table['table_number']} ({table['section']}) reserved for {guests} guest(s) on {norm_date} at {time_slot}.",
                "/student/seat-booking",
            ))

        logger.info("seat_booked", extra={"event": "seat_booked", "extra_data": {"booking_id": booking_id, "table_id": table_id, "date": norm_date, "slot": time_slot}})
        return {
            "booking_id": booking_id,
            "booking_code": booking_code,
            "table_number": table["table_number"],
            "section": table["section"],
            "time_slot": time_slot,
            "booking_date": norm_date,
        }

    def smart_allocate_table(self, guests_count: int, booking_date: str, time_slot: str) -> Optional[Dict[str, Any]]:
        """AI Smart Allocation: Finds the optimal matching table with minimal wasted seats."""
        tables = query_db("""
            SELECT t.* FROM seat_tables t
            WHERE t.is_active = 1 AND t.capacity >= %s
            AND t.id NOT IN (
                SELECT b.table_id FROM seat_bookings b
                WHERE b.booking_date = %s AND b.time_slot = %s AND b.status = 'CONFIRMED'
            )
            ORDER BY t.capacity ASC, t.table_number ASC
        """, (guests_count, booking_date, time_slot))
        return tables[0] if tables else None

    def update_booking_status(self, booking_id: int, new_status: str) -> Dict[str, Any]:
        """Transitions an advance seat reservation to CHECKED_IN, COMPLETED, or NO_SHOW with lifecycle timestamps."""
        target = str(new_status or "").strip().upper()
        if target not in ("CHECKED_IN", "COMPLETED", "NO_SHOW"):
            raise ValueError("Unsupported booking status transition.")
        with self._booking_lock, db_transaction():
            booking = query_db("SELECT * FROM seat_bookings WHERE id = %s", (int(booking_id),), one=True)
            if not booking:
                raise ValueError("Reservation not found.")
            if booking["status"] == "CANCELLED":
                raise ValueError("Cannot update a cancelled reservation.")
            if target == "CHECKED_IN":
                execute_db(
                    "UPDATE seat_bookings SET status = 'CHECKED_IN', checked_in_at = COALESCE(checked_in_at, NOW()) WHERE id = %s",
                    (int(booking_id),),
                )
            elif target == "COMPLETED":
                execute_db(
                    "UPDATE seat_bookings SET status = 'COMPLETED', checked_in_at = COALESCE(checked_in_at, NOW()), completed_at = COALESCE(completed_at, NOW()) WHERE id = %s",
                    (int(booking_id),),
                )
            else:
                execute_db("UPDATE seat_bookings SET status = 'NO_SHOW' WHERE id = %s", (int(booking_id),))
        return {"success": True, "booking_id": int(booking_id), "status": target}

    def cancel_booking(self, booking_id: int, user_id: int, is_admin: bool = False, reason: Optional[str] = None) -> Dict[str, Any]:
        """Atomically cancels a table reservation and notifies student."""
        clean_reason = str(reason).strip()[:255] if reason else ("Cancelled by admin" if is_admin else "Cancelled by student")
        with self._booking_lock, db_transaction():
            if is_admin:
                booking = query_db("""
                    SELECT b.*, t.table_number, t.section
                    FROM seat_bookings b
                    JOIN seat_tables t ON b.table_id = t.id
                    WHERE b.id = %s
                """, (booking_id,), one=True)
            else:
                booking = query_db("""
                    SELECT b.*, t.table_number, t.section
                    FROM seat_bookings b
                    JOIN seat_tables t ON b.table_id = t.id
                    WHERE b.id = %s AND b.student_id = %s
                """, (booking_id, user_id), one=True)

            if not booking:
                raise ValueError("Reservation not found or unauthorized.")
            if booking["status"] == "CANCELLED":
                raise ValueError("This table reservation has already been cancelled.")

            execute_db(
                "UPDATE seat_bookings SET status = 'CANCELLED', cancelled_at = COALESCE(cancelled_at, NOW()), cancellation_reason = COALESCE(cancellation_reason, %s) WHERE id = %s",
                (clean_reason, booking_id),
            )
            msg = f"Your reservation for Table {booking['table_number']} ({booking['section']}) on {booking['booking_date']} at {booking['time_slot']} has been cancelled."
            execute_db("""
                INSERT INTO notifications (user_id, title, message, type, link, created_at)
                VALUES (%s, %s, %s, 'seat', %s, NOW())
            """, (
                booking["student_id"],
                f"Table {booking['table_number']} Cancelled",
                msg,
                "/student/seat-booking",
            ))

        return {
            "success": True,
            "booking_id": booking_id,
            "table_number": booking["table_number"],
            "section": booking["section"],
            "booking_date": str(booking["booking_date"]),
            "time_slot": booking["time_slot"],
            "message": msg,
        }


# Singleton instance
seat_service = SeatService()
