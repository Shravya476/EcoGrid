    for item in appliances:
        previous = saved_plan.get(item["key"], {})
        if previous:
            item["default"] = previous.get("hours", item["default"])
            if item["key"] == "other":
                item["watts"] = previous.get("watts", 0)
                item["name"] = previous.get("name", item["name"])
    ctx = {"date": raw, "error": None, "appliances": appliances,
           "system_kw": request.args.get("system_kw", saved_profile.get("system_kw", "5")), "plan_ready": False,
           "generation_error": None, "generation_kwh": None,
           "monthly_bill": request.args.get("monthly_bill", saved_profile.get("monthly_bill", session.get("energy_monthly_bill", ""))),
           "monthly_units": request.args.get("monthly_units", saved_profile.get("monthly_units", session.get("energy_monthly_units", ""))),
           "tariff": request.args.get("tariff", saved_profile.get("tariff", session.get("energy_tariff", "8")))}
    if day is None:
        ctx["error"] = "That is not a valid date."
        return render_template("consumption.html", **ctx)

    # Primary consumption estimate comes from the electricity bill / monthly kWh.
    bill_data = bill_based_consumption(ctx["monthly_bill"], ctx["monthly_units"], ctx["tariff"])
    ctx["bill_data"] = bill_data
    if bill_data:
        session["energy_monthly_bill"] = ctx["monthly_bill"]
        session["energy_monthly_units"] = ctx["monthly_units"]
        session["energy_tariff"] = ctx["tariff"]

    # Keep the historical AI profile as a secondary reference, but do not use it
    # as the user's personal consumption estimate.
    d = demand_for(day)
    ctx.update({
        "mode": d["mode"], "mape": DEM["test_mape"],
        "chart": chart_png(f"Energy consumption forecast - {day:%d %b %Y}", "Demand (kW, scaled to plant size)",
                           d["expected"], d["low"], d["high"], d["actual"]),
        "total_exp": float(d["expected"].sum()), "peak": float(d["expected"].max()),
        "peak_hour": int(d["expected"].argmax()),
        "total_actual": None if d["actual"] is None else float(d["actual"].sum())})

    # Appliance energy = rated power (kW) x user-entered operating hours.
    custom_total = 0.0
    for item in appliances:
        try:
            hours = float(request.args.get(item["key"] + "_hours", item["default"]))
        except (TypeError, ValueError):
            hours = float(item["default"])
        hours = min(24.0, max(0.0, hours))
        if item["key"] == "other":
            item["custom_name"] = (request.args.get("other_name") or "Other appliance").strip()[:60] or "Other appliance"
            try:
                item["watts"] = min(1000000.0, max(0.0, float(request.args.get("other_watts", "0"))))
            except (TypeError, ValueError):
                item["watts"] = 0.0
            item["name"] = item["custom_name"]
            item["description"] = "Custom appliance entered by you"
        item["hours"] = hours
        item["energy"] = item["watts"] / 1000.0 * hours
        custom_total += item["energy"]
    ctx["appliance_total"] = custom_total
    ctx["plan_ready"] = True
    plan = {a["key"]: {"name": a["name"], "watts": a["watts"], "hours": a["hours"],
                       "essential": a["essential"], "energy_kwh": a["energy"]} for a in appliances}

    # Save the user's appliance plan and bill inputs so they are restored next time.
    try:
        system_kw = float(ctx["system_kw"] or 5.0)
    except (TypeError, ValueError):
        system_kw = 5.0
    system_kw = min(100000.0, max(0.1, system_kw))
    ctx["system_kw"] = system_kw
    ctx["plan"] = plan

    def optional_number(value):
        try:
            value = str(value).strip()
            return float(value) if value else None
        except (TypeError, ValueError):
            return None

    monthly_bill_value = optional_number(ctx["monthly_bill"])
    monthly_units_value = optional_number(ctx["monthly_units"])
    tariff_value = optional_number(ctx["tariff"]) or 8.0
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        con.execute(
            "INSERT INTO consumption_profiles "
            "(username, monthly_bill, monthly_units, tariff, system_kw, appliance_plan_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(username) DO UPDATE SET "
            "monthly_bill=excluded.monthly_bill, monthly_units=excluded.monthly_units, "
            "tariff=excluded.tariff, system_kw=excluded.system_kw, "
            "appliance_plan_json=excluded.appliance_plan_json, updated_at=excluded.updated_at",
            (session["user"], monthly_bill_value, monthly_units_value,
             tariff_value, system_kw, json.dumps(plan), now)
        )

    # Forecast generation for the same selected date using the user's chosen
    # location and system capacity. A weather-service failure should not stop
    # the consumption page from loading.
    loc = dict(current_loc())
    loc["kw"] = system_kw
    try:
        generation_result = generation_for(day, loc, horizon=24)
        ctx.update({
            "generation_kwh": float(generation_result["energy"]),
            "generation_low_kwh": float(generation_result["low_energy"]),
            "generation_high_kwh": float(generation_result["high_energy"]),
            "generation_peak_kw": float(generation_result["peak"]),
            "generation_chart": chart_png(
                f"Solar generation forecast - {day:%d %b %Y}",
                "Power (kW)", generation_result["expected"],
                generation_result["low"], generation_result["high"],
                timestamps=generation_result["timestamps"]
            ),
        })
    except Exception as exc:
        app.logger.warning("Consumption page solar forecast unavailable: %s", exc)
        ctx["generation_error"] = (
            "Solar generation forecast is temporarily unavailable. "
            "Your appliance and consumption estimates are still shown."
        )

    daily_consumption = float(bill_data["daily_kwh"]) if bill_data else None
    ctx.update({
        "daily_consumption": daily_consumption,
        "monthly_consumption": float(bill_data["monthly_kwh"]) if bill_data else None,
        "consumption_source": bill_data["source"] if bill_data else None,
        "appliance_total": float(custom_total),
        "essential_total": sum(a["energy"] for a in appliances if a["essential"]),
        "flexible_total": sum(a["energy"] for a in appliances if not a["essential"]),
        "energy_balance": (ctx["generation_kwh"] - daily_consumption)
                          if ctx.get("generation_kwh") is not None and daily_consumption is not None else None,
    })

    # Keep a history record for the user's selected date.
    try:
        save_forecast(
            session["user"], "consumption_plan", loc, day.date().isoformat(), 24,
            ctx.get("generation_kwh"), consumption=daily_consumption,
            capacity=system_kw, details={"appliance_total_kwh": custom_total, "appliance_plan": plan}
        )
    except Exception:
        app.logger.exception("Could not save EcoGrid consumption forecast history")

    return render_template("consumption.html", **ctx)
