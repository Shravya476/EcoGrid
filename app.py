            item["name"] = item["custom_name"]
            item["description"] = "Custom appliance entered by you"
        item["hours"] = hours
        item["energy"] = item["watts"] / 1000.0 * hours
        custom_total += item["energy"]
    ctx["appliance_total"] = custom_total
    ctx["plan_ready"] = True
    plan = {a["key"]: {"name": a["name"], "watts": a["watts"], "hours": a["hours"],
                       "essential": a["essential"], "energy_kwh": a["energy"]} for a in appliances}
    with db() as con:
        con.execute("""INSERT INTO consumption_profiles
            (username,monthly_bill,monthly_units,tariff,system_kw,appliance_plan_json,updated_at)
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(username) DO UPDATE SET
            monthly_bill=excluded.monthly_bill,monthly_units=excluded.monthly_units,
            tariff=excluded.tariff,system_kw=excluded.system_kw,
            appliance_plan_json=excluded.appliance_plan_json,updated_at=excluded.updated_at""",
            (session["user"], ctx["monthly_bill"] or None, ctx["monthly_units"] or None,
             float(ctx["tariff"] or 8), float(ctx["system_kw"] or 5), json.dumps(plan),
             datetime.now(timezone.utc).isoformat()))

    try:
        system_kw = float(request.args.get("system_kw", "5"))
        if not (0.1 <= system_kw <= 100000):
            raise ValueError("Enter a solar system size between 0.1 and 100000 kW.")
        loc = dict(current_loc())
        loc["kw"] = system_kw
        solar = generation_for(day, loc)
        generation_kwh = float(np.sum(solar["expected"]))
        ctx["generation_kwh"] = generation_kwh
        ctx["system_kw"] = system_kw
        ctx["energy_balance"] = generation_kwh - custom_total
        ctx["shortage_kwh"] = max(0.0, custom_total - generation_kwh)

        # Reduce flexible loads first. Essential appliances are never recommended to stop.
        reducible_order = ["ev", "heater", "washer", "tv", "ac"]
        remaining = ctx["shortage_kwh"]
        suggestions = []
        by_key = {a["key"]: a for a in appliances}
        for key in reducible_order:
            item = by_key[key]
            if remaining <= 0.01 or item["hours"] <= 0:
                continue
            kw = item["watts"] / 1000.0
            reduce_hours = min(item["hours"], remaining / kw)
            saved = reduce_hours * kw
            if saved > 0.01:
                suggestions.append({"name": item["name"], "hours": reduce_hours, "saved": saved,
                                    "description": item["description"]})
                remaining -= saved
        ctx["suggestions"] = suggestions
        ctx["uncovered_shortage"] = max(0.0, remaining)
        ctx["generation_mode"] = solar["mode"]
        save_forecast(session["user"], "consumption_plan", current_loc(), day.date().isoformat(),
                      24, generation_kwh, consumption=custom_total, capacity=system_kw,
                      details={"appliances": plan, "shortage_kwh": ctx["shortage_kwh"],
                               "uncovered_shortage_kwh": ctx["uncovered_shortage"]})
    except Exception as e:
        ctx["generation_error"] = str(e)[:220]
        ctx["suggestions"] = []
        ctx["uncovered_shortage"] = None
    return render_template("consumption.html", **ctx)

@app.route("/api/profile")
@login_required
def api_profile():
    """Return the signed-in user's saved EcoGrid settings and location."""
    with db() as con:
        settings = con.execute("SELECT * FROM user_settings WHERE username=?", (session["user"],)).fetchone()
        location = con.execute("SELECT name,lat,lon,updated_at FROM user_locations WHERE username=?", (session["user"],)).fetchone()
        consumption = con.execute("SELECT monthly_bill,monthly_units,tariff,system_kw,appliance_plan_json,updated_at FROM consumption_profiles WHERE username=?", (session["user"],)).fetchone()
    return jsonify({"ok": True, "username": session["user"],
                    "plant": dict(settings) if settings else None,
                    "location": dict(location) if location else None,
                    "consumption": dict(consumption) if consumption else None})


@app.route("/api/history")
@login_required
def api_history():
    """Return recent saved forecast records for the signed-in user only."""
    try:
        limit = min(100, max(1, int(request.args.get("limit", "20"))))
    except ValueError:
        limit = 20
    with db() as con:
        rows = con.execute("""SELECT id,forecast_type,location_name,latitude,longitude,forecast_date,
            horizon_hours,generation_kwh,consumption_kwh,energy_balance_kwh,capacity_kw,created_at
            FROM forecast_history WHERE username=? ORDER BY id DESC LIMIT ?""",
            (session["user"], limit)).fetchall()
    return jsonify({"ok": True, "records": [dict(r) for r in rows]})


@app.route("/cloud-monitoring")
@login_required
def cloud_monitoring():
    loc = current_loc()
    session["loc"] = loc
    coverage = cloud_live.coverage(loc["lat"], loc["lon"])
    return render_template("cloud_monitoring.html", loc=loc, coverage=coverage)


@app.route("/api/cloud")
@login_required
def api_cloud():
    try:
        loc = session.get("loc") or DEFAULT_LOC
        return jsonify(cloud_live.get_outlook(lat=loc["lat"], lon=loc["lon"], offset_seconds=loc.get("offset"),
                                              reference=loc["reference"], demo=request.args.get("demo") == "1"))
    except Exception as e:
        return jsonify({"ok": False, "message": "Cloud outlook failed: " + str(e)[:150]})


if __name__ == "__main__":
    app.run(debug=True)
