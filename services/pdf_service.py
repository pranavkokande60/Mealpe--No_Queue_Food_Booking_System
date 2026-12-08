import datetime
import io
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_RIGHT, TA_LEFT
from database.db import query_db
from utils.security import escape_pdf_text


class PDFService:
    """
    Generates XML/markup-escaped digital order receipts and executive admin reports in PDF format.
    """

    VALID_REPORT_TYPES = ("sales", "inventory", "wastage", "demand")

    def generate_order_receipt_pdf(self, order_id: int) -> io.BytesIO:
        """Generates a modern digital invoice PDF receipt for a specific order with escaped fields."""
        order = query_db("""
            SELECT o.*, u.name as student_name, u.student_id as student_id_code, u.email as student_email, u.phone as student_phone
            FROM orders o
            JOIN users u ON o.student_id = u.id
            WHERE o.id = %s
        """, (order_id,), one=True)

        if not order:
            raise ValueError(f"Order #{order_id} not found.")

        items = query_db("""
            SELECT oi.*, f.name as food_name, f.calories
            FROM order_items oi
            JOIN food_items f ON oi.food_id = f.id
            WHERE oi.order_id = %s
        """, (order_id,)) or []

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "ReceiptTitle",
            parent=styles["Heading1"],
            fontSize=22,
            leading=26,
            textColor=colors.HexColor("#E23744"),
            alignment=TA_LEFT,
            fontName="Helvetica-Bold",
        )
        subtitle_style = ParagraphStyle(
            "ReceiptSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#64748B"),
            alignment=TA_LEFT,
        )
        right_style = ParagraphStyle(
            "RightText",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#334155"),
            alignment=TA_RIGHT,
        )
        bold_label = ParagraphStyle(
            "BoldLabel",
            parent=styles["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#1E293B"),
            fontName="Helvetica-Bold",
        )

        elements = []
        date_str = (
            order["created_at"].strftime("%Y-%m-%d")
            if hasattr(order["created_at"], "strftime")
            else str(order.get("created_at") or "").split()[0]
        )
        safe_order_num = escape_pdf_text(order.get("order_number"))
        safe_date = escape_pdf_text(date_str)
        safe_name = escape_pdf_text(order.get("student_name"))
        safe_stu_code = escape_pdf_text(order.get("student_id_code") or "N/A")
        safe_email = escape_pdf_text(order.get("student_email"))
        safe_status = escape_pdf_text(order.get("order_status"))
        safe_pay_method = escape_pdf_text((order.get("payment_method") or "UNKNOWN").upper())
        safe_pay_status = escape_pdf_text(order.get("payment_status"))
        safe_pickup = escape_pdf_text(order.get("pickup_time") or "Asap")

        header_data = [[
            Paragraph("<b>SMART CANTEEN</b><br/><font size=9 color='#64748B'>AI-Powered Campus Dining</font>", title_style),
            Paragraph(f"<b>TAX INVOICE / RECEIPT</b><br/>Invoice #: <b>{safe_order_num}</b><br/>Date: {safe_date}", right_style),
        ]]
        header_table = Table(header_data, colWidths=[280, 240])
        header_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        elements.append(header_table)
        elements.append(Spacer(1, 15))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#E23744"), spaceAfter=15))

        cust_info = [[
            Paragraph(
                f"<b>Customer Details:</b><br/>Name: {safe_name}<br/>Student ID: {safe_stu_code}<br/>Email: {safe_email}",
                subtitle_style,
            ),
            Paragraph(
                f"<b>Order Details:</b><br/>Status: <b>{safe_status}</b><br/>Payment: {safe_pay_method} ({safe_pay_status})<br/>Estimated Ready: <b>{safe_pickup}</b>",
                right_style,
            ),
        ]]
        cust_table = Table(cust_info, colWidths=[280, 240])
        cust_table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("PADDING", (0, 0), (-1, -1), 10),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ]))
        elements.append(cust_table)
        elements.append(Spacer(1, 20))

        table_data = [[
            Paragraph("<b>Item Description</b>", bold_label),
            Paragraph("<b>Qty</b>", bold_label),
            Paragraph("<b>Unit Price</b>", bold_label),
            Paragraph("<b>Subtotal</b>", right_style),
        ]]
        for it in items:
            safe_food = escape_pdf_text(it.get("food_name"))
            kcal = int(it.get("calories") or 250)
            qty = int(it.get("quantity") or 1)
            u_price = float(it.get("unit_price") or 0.0)
            sub_p = float(it.get("subtotal") or 0.0)
            table_data.append([
                Paragraph(f"<b>{safe_food}</b><br/><font size=8 color='#64748B'>{kcal} kcal</font>", subtitle_style),
                Paragraph(str(qty), subtitle_style),
                Paragraph(f"₹{u_price:.2f}", subtitle_style),
                Paragraph(f"₹{sub_p:.2f}", right_style),
            ])

        total_amt = float(order.get("total_amount") or 0.0)
        disc_amt = float(order.get("discount_amount") or 0.0)
        tax_amt = float(order.get("tax_amount") or 0.0)
        final_amt = float(order.get("final_amount") or 0.0)

        table_data.append(["", "", Paragraph("<b>Subtotal:</b>", bold_label), Paragraph(f"₹{total_amt:.2f}", right_style)])
        if disc_amt > 0:
            table_data.append(["", "", Paragraph("<b>Discount:</b>", bold_label), Paragraph(f"- ₹{disc_amt:.2f}", right_style)])
        table_data.append(["", "", Paragraph("<b>GST (5%):</b>", bold_label), Paragraph(f"₹{tax_amt:.2f}", right_style)])
        table_data.append(["", "", Paragraph("<b>GRAND TOTAL:</b>", title_style), Paragraph(f"<b>₹{final_amt:.2f}</b>", title_style)])

        items_table = Table(table_data, colWidths=[240, 50, 110, 120])
        items_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("GRID", (0, 0), (-1, len(items)), 0.5, colors.HexColor("#E2E8F0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING", (0, 0), (-1, -1), 8),
            ("LINEABOVE", (2, len(items) + 1), (3, -1), 1, colors.HexColor("#CBD5E1")),
        ]))
        elements.append(items_table)
        elements.append(Spacer(1, 30))

        elements.append(Paragraph("<b>Thank you for dining with Smart Canteen!</b>", ParagraphStyle("FooterBold", parent=styles["Normal"], alignment=TA_CENTER, fontName="Helvetica-Bold", textColor=colors.HexColor("#1E293B"))))
        elements.append(Paragraph("Please present this digital receipt or your Order ID at the pickup counter.", ParagraphStyle("FooterNote", parent=styles["Normal"], alignment=TA_CENTER, fontSize=9, textColor=colors.HexColor("#64748B"))))

        doc.build(elements)
        buffer.seek(0)
        return buffer

    def generate_admin_report_pdf(self, report_type: str = "sales") -> io.BytesIO:
        """Generates executive admin summary reports across sales, inventory, wastage, and demand."""
        norm_type = str(report_type or "sales").strip().lower()
        if norm_type not in self.VALID_REPORT_TYPES:
            raise ValueError(f"Unsupported report_type '{norm_type}'.")

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=36,
            leftMargin=36,
            topMargin=36,
            bottomMargin=36,
        )

        styles = getSampleStyleSheet()
        elements = []
        title_text = {
            "sales": "CANTEEN EXECUTIVE SALES & REVENUE REPORT",
            "inventory": "SMART INVENTORY & STOCK VALUATION REPORT",
            "wastage": "FOOD WASTE ANALYSIS & PREVENTION REPORT",
            "demand": "AI DEMAND FORECAST & KITCHEN PRODUCTION PLAN",
        }[norm_type]

        elements.append(Paragraph(f"<b>{escape_pdf_text(title_text)}</b>", ParagraphStyle("RepTitle", fontSize=18, leading=22, textColor=colors.HexColor("#E23744"), fontName="Helvetica-Bold")))
        elements.append(Paragraph(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Smart Canteen AI Platform", styles["Normal"]))
        elements.append(Spacer(1, 15))
        elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=15))

        if norm_type == "sales":
            orders = query_db("""
                SELECT o.order_number, u.name as student, o.final_amount, o.payment_method, o.order_status, o.created_at
                FROM orders o
                JOIN users u ON o.student_id = u.id
                ORDER BY o.created_at DESC LIMIT 25
            """) or []
            table_data = [["Order #", "Student", "Amount", "Payment", "Status", "Date/Time"]]
            for o in orders:
                table_data.append([
                    str(o.get("order_number") or ""),
                    str(o.get("student") or "")[:24],
                    f"₹{float(o.get('final_amount') or 0):.2f}",
                    str(o.get("payment_method") or "").upper(),
                    str(o.get("order_status") or ""),
                    str(o.get("created_at") or "")[:19],
                ])
            col_widths = [80, 110, 70, 80, 80, 100]
            hdr_color = "#E23744"
        elif norm_type == "inventory":
            items = query_db("SELECT * FROM inventory ORDER BY current_stock ASC") or []
            table_data = [["Item Name", "Category", "Current Stock", "Unit", "Min Reorder", "Status"]]
            for it in items:
                table_data.append([
                    str(it.get("item_name") or "")[:26],
                    str(it.get("category") or "")[:16],
                    str(it.get("current_stock") or 0),
                    str(it.get("unit") or ""),
                    str(it.get("min_threshold") or 0),
                    str(it.get("status") or ""),
                ])
            col_widths = [140, 90, 80, 60, 70, 80]
            hdr_color = "#1E293B"
        elif norm_type == "wastage":
            from services.inventory_service import inventory_service
            waste = inventory_service.get_waste_analytics()
            table_data = [["Material", "Type", "Wasted Qty", "Est. Cost", "Events", "Action"]]
            for mat in waste.get("frequently_wasted_materials", [])[:20]:
                table_data.append([
                    str(mat.get("item_name") or "")[:22],
                    str(mat.get("dominant_reason") or ""),
                    f"{mat.get('total_qty', 0)} {mat.get('unit', '')}",
                    f"₹{float(mat.get('waste_cost') or 0):.2f}",
                    str(mat.get("event_count") or 0),
                    str(mat.get("recommendation") or "")[:36],
                ])
            col_widths = [110, 65, 70, 65, 45, 165]
            hdr_color = "#B91C1C"
        else:
            from ai.demand_prediction import demand_predictor
            preds = demand_predictor.predict_daily_demand(datetime.date.today() + datetime.timedelta(days=1)) or []
            table_data = [["Dish", "Predicted", "Interval", "Stock", "Prep Qty", "Action"]]
            for p in preds[:25]:
                table_data.append([
                    str(p.get("food_name") or "")[:24],
                    str(p.get("predicted_demand") or 0),
                    f"{p.get('pred_low', 0)}-{p.get('pred_high', 0)}",
                    str(p.get("current_stock") or 0),
                    str(p.get("recommended_prep_qty") or 0),
                    str(p.get("prep_action") or "")[:34],
                ])
            col_widths = [120, 55, 55, 45, 55, 190]
            hdr_color = "#1D4ED8"

        t = Table(table_data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(hdr_color)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        elements.append(t)
        doc.build(elements)
        buffer.seek(0)
        return buffer


# Singleton instance
pdf_service = PDFService()
