"""AI Travel Planner Streamlit entry point."""
from __future__ import annotations
import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from modules.database import TravelDatabase
from modules.planner import TravelPlanner
from modules.evaluation import ItineraryEvaluator
from modules.analytics import AnalyticsService
from modules.comparison import ComparisonService
from modules.feedback import FeedbackService
from modules.location import DestinationResolver
from modules.logger import configure_logging
from modules.utils import validate_trip, validate_destination_resolution, safe_filename, export_itinerary_pdf, export_itinerary_docx

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
LOGGER = configure_logging(ROOT)
st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="wide")

@st.cache_resource
def get_db(): return TravelDatabase()

def show_plan(plan):
    st.subheader(f"✈️ {plan.get('canonical_destination') or plan['destination']} · {plan['duration_days']} days")
    st.caption(f"Generated in {plan['response_time_seconds']:.2f}s · {plan['model']}")
    st.markdown(plan['itinerary'])
    scores = {k.replace('_score','').replace('_',' ').title(): plan[k] for k in ('coverage_score','budget_match_score','interest_match_score','readability_score','duplicate_score','overall_quality_score') if k in plan}
    with st.expander("Research quality evaluation"): st.dataframe(scores, use_container_width=True)

def planner(db, key):
    st.title("Plan your journey"); st.caption("Personalized itineraries powered by Groq and GPT-OSS 20B.")
    with st.form("trip"):
        c1,c2=st.columns(2)
        with c1:
            destination=st.text_input("Destination", placeholder="e.g., Kyoto, Japan")
            duration=st.number_input("Trip duration (days)",1,30,5)
            budget=st.selectbox("Budget",["Low","Mid-range","Luxury"])
            style=st.selectbox("Travel style",["Solo","Couple","Family","Friends","Business"])
        with c2:
            accommodation=st.selectbox("Accommodation",["Hotel","Hostel","Apartment / Airbnb","Resort","No preference"])
            interests=st.multiselect("Interests",["Culture","History","Food","Nature","Adventure","Shopping","Nightlife","Wellness","Photography"])
            pace=st.radio("Travel pace",["Relaxed","Balanced","Packed"], horizontal=True)
        verify=st.form_submit_button("Verify destination",type="primary",use_container_width=True)
    if verify:
        trip={"destination":destination,"duration_days":int(duration),"budget":budget,"travel_style":style,"accommodation":accommodation,"interests":interests,"travel_pace":pace}
        errors=validate_trip(trip)
        if errors:
            st.session_state.pop("resolved_trip", None)
            for error in errors: st.error(error)
        else:
            location=DestinationResolver.resolve(trip["destination"])
            trip["canonical_destination"]=location.canonical_name
            st.session_state.resolved_trip={"trip":trip,"location":location}
            st.session_state.pop("plan", None)

    if resolved:=st.session_state.get("resolved_trip"):
        trip, location = resolved["trip"], resolved["location"]
        loc_errors=validate_destination_resolution(location.verified)
        if loc_errors:
            for error in loc_errors: st.error(error)
        else:
            st.success(f"Verified destination: **{location.canonical_name}** (source: {location.source})")
            confirmed=st.checkbox(f"Confirm this is the intended destination: {location.canonical_name}", key="destination_confirmed")
            if st.button("Generate itinerary", type="primary", use_container_width=True, disabled=not confirmed):
                try:
                    with st.spinner("Creating your itinerary…"):
                        result=TravelPlanner(api_key=key).generate(trip)
                        prior=db.itineraries(); old=prior['itinerary'].tolist() if not prior.empty else []
                        scores=ItineraryEvaluator().evaluate(result.itinerary,trip,old)
                        ident=db.save_itinerary(trip,result.prompt,result.itinerary,result.response_time_seconds,result.model,scores)
                        st.session_state.plan={"id":ident,**trip,"itinerary":result.itinerary,"response_time_seconds":result.response_time_seconds,"model":result.model,**scores}
                    st.success("Itinerary saved to SQLite and CSV.")
                except Exception as exc:
                    LOGGER.exception("Planner error"); st.error(f"Generation failed: {exc}")
    if plan:=st.session_state.get("plan"):
        show_plan(plan); display_destination=plan.get('canonical_destination') or plan['destination']; name=safe_filename(display_destination,"")
        try:
            pdf=export_itinerary_pdf(f"AI Travel Plan — {display_destination}",plan['itinerary'],ROOT/'exports'/f'{name}.pdf')
            docx=export_itinerary_docx(f"AI Travel Plan — {display_destination}",plan['itinerary'],ROOT/'exports'/f'{name}.docx')
            a,b,c=st.columns(3)
            a.download_button("Markdown",plan['itinerary'],f'{name}.md','text/markdown')
            b.download_button("PDF",pdf.read_bytes(),pdf.name,'application/pdf')
            c.download_button("DOCX",docx.read_bytes(),docx.name,'application/vnd.openxmlformats-officedocument.wordprocessingml.document')
        except OSError as exc: st.warning(f"Report export failed: {exc}")

def history(db):
    st.title("Itinerary history"); records=db.itineraries()
    if records.empty: st.info("No itineraries yet."); return
    st.dataframe(records.drop(columns=['prompt','itinerary']),use_container_width=True,hide_index=True)
    for _,row in records.iterrows():
        label=getattr(row,"canonical_destination",None) or row.destination
        with st.expander(f"{label} · {row.created_at[:10]}"): st.markdown(row.itinerary)

def analytics(db):
    st.title("Research dashboard"); itineraries,feedback=db.itineraries(),db.feedback(); s=AnalyticsService.summary(itineraries,feedback)
    a,b,c,d=st.columns(4); a.metric("Itineraries",s['total']); b.metric("Avg response",f"{s['average_response']:.2f}s"); c.metric("Popular destination",s['popular_destination']); d.metric("Avg rating",f"{s['average_rating']:.2f}/5" if s['average_rating'] else "No ratings")
    for chart in AnalyticsService.charts(itineraries,feedback).values(): st.plotly_chart(chart,use_container_width=True)
    data=db.research_dataset(); st.subheader("Research dataset"); st.dataframe(data,use_container_width=True,hide_index=True)
    st.download_button("Download CSV",data.to_csv(index=False).encode(),"research_dataset.csv","text/csv")

def feedback(db):
    st.title("Feedback"); records=db.itineraries(); choices={"Not linked to an itinerary":None}; choices.update({f"#{r.id} — {r.destination}":int(r.id) for r in records.itertuples()})
    with st.form("feedback",clear_on_submit=True):
        selected=st.selectbox("Related itinerary",choices); a,b,c,d=st.columns(4)
        p=a.slider("Personalization",1,5,4); practical=b.slider("Practicality",1,5,4); ease=c.slider("Ease of use",1,5,4); overall=d.slider("Overall",1,5,4)
        comments=st.text_area("Comments (optional)",max_chars=2000); submit=st.form_submit_button("Submit feedback",type="primary")
    if submit:
        try: FeedbackService.validate(p,practical,ease,overall); db.save_feedback(choices[selected],p,practical,ease,overall,comments); st.success("Feedback saved.")
        except ValueError as exc: st.error(str(exc))

def main():
    db=get_db()
    with st.sidebar:
        st.title("✈️ AI Travel Planner"); st.caption("Generative AI research prototype")
        key=st.text_input("Groq API key",os.getenv("GROQ_API_KEY",""),type="password")
        page=st.radio("Navigation",["Planner","History","Analytics","Comparison","Feedback","About"],label_visibility="collapsed")
        st.divider(); st.caption("Model: "+os.getenv("GROQ_MODEL","openai/gpt-oss-20b"))
    if page=="Planner": planner(db,key)
    elif page=="History": history(db)
    elif page=="Analytics": analytics(db)
    elif page=="Comparison": st.title("Platform comparison"); st.caption("Verify changing third-party features before publication."); st.dataframe(ComparisonService.table(),use_container_width=True,hide_index=True)
    elif page=="Feedback": feedback(db)
    else: st.title("About"); st.markdown("""**AI Travel Planner Using Generative Artificial Intelligence: A Streamlit-Based Approach with Large Language Models**

This prototype creates personalized itineraries using the configured Groq-hosted model (currently GPT-OSS 20B) and records inputs, latency, transparent heuristic quality scores, and feedback in SQLite/CSV. Verify all AI-generated travel advice, safety details, emergency contacts, prices, and availability through official sources before travel.""")
if __name__=="__main__": main()
