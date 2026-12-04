
# RetailSphere - Main Application with Sidebar Navigation

import streamlit as st
import pandas as pd
import plotly.express as px

# Create PostgreSQL connection
from sqlalchemy import create_engine
from urllib.parse import quote_plus

def get_dw_engine(host, port, database, username, password):
    connection_url = (
        f"postgresql+psycopg2://{quote_plus(username)}:"
        f"{quote_plus(password)}@{host}:{port}/{database}"
    )

    return create_engine(
        connection_url,
        connect_args={"sslmode": "require"},
        pool_pre_ping=True
    )


# Page configuration
st.set_page_config(
    page_title="RetailSphere",
    page_icon="🛍️",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #171B26;
}
h1, h2, h3 {
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Load cleaned dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_online_retail.csv")

df = load_data()

# Sidebar navigation
st.sidebar.title("🛍️ RetailSphere")
st.sidebar.caption("E-Commerce Analytics Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview Dashboard",
        "Data Explorer",
        "Sales Analytics",
        "Regression",
        "Classification",
        "Market Basket Analysis",
        "Customer Segmentation",
        "Data Warehouse",
        "OLAP Analysis",
        "Data Mart"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("RetailSphere Project")

# Overview Dashboard
if page == "Overview Dashboard":

    st.title("🛍️ RetailSphere")
    st.subheader("E-Commerce Data Warehousing & Predictive Analytics")

    st.markdown("---")
    st.header("Welcome to RetailSphere")

    st.write("""
    RetailSphere is an integrated e-commerce analytics platform
    combining data analysis, machine learning, market basket
    analysis, customer segmentation and data warehousing.
    """)

    # Display key metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Total Countries", df["Country"].nunique())

    with col3:
        st.metric("Total Revenue", f"£{df['Revenue'].sum():,.2f}")

    st.markdown("---")

    # Dataset preview
    st.header("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    # Revenue by country
    st.header("Revenue by Country")

    country_data = (
        df.groupby("Country")["Revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig = px.bar(
        country_data,
        x="Country",
        y="Revenue",
        title="Top 10 Countries by Revenue",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)


# Data Explorer Page
elif page == "Data Explorer":

    st.title("Data Explorer")
    st.write("Explore and filter the cleaned retail dataset.")

    # Dataset information
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Rows", f"{len(df):,}")

    with col2:
        st.metric("Total Columns", len(df.columns))

    with col3:
        st.metric("Missing Values", f"{df.isnull().sum().sum():,}")

    st.markdown("---")

    # Country filter
    st.subheader("Filter Dataset")

    countries = sorted(df["Country"].dropna().unique())

    selected_country = st.selectbox(
        "Select Country",
        ["All Countries"] + countries
    )

    if selected_country == "All Countries":
        filtered_df = df.copy()
    else:
        filtered_df = df[df["Country"] == selected_country]

    # Row selection
    number_of_rows = st.slider(
        "Number of rows to display",
        min_value=5,
        max_value=100,
        value=10
    )

    st.write(f"Filtered Records: {len(filtered_df):,}")

    # Display dataset
    st.dataframe(
        filtered_df.head(number_of_rows),
        use_container_width=True
    )

    # Download filtered dataset
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Filtered Dataset",
        data=csv_data,
        file_name="retailsphere_filtered_data.csv",
        mime="text/csv"
    )

    # Dataset statistics
    st.markdown("---")
    st.subheader("Dataset Statistics")
    st.dataframe(
        filtered_df.describe(include="all").transpose(),
        use_container_width=True
    )


# Sales Analytics Page
elif page == "Sales Analytics":

    st.title("Sales Analytics")
    st.write("Explore sales trends and business performance.")

    # Prepare date and time columns
    sales_df = df.copy()
    sales_df["InvoiceDate"] = pd.to_datetime(sales_df["InvoiceDate"])

    # Key metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Revenue", f"£{sales_df['Revenue'].sum():,.2f}")

    with col2:
        st.metric("Total Invoices", f"{sales_df['Invoice'].nunique():,}")

    with col3:
        st.metric("Total Products", f"{sales_df['StockCode'].nunique():,}")

    st.markdown("---")

    # Monthly revenue trend
    st.subheader("Monthly Revenue Trend")

    monthly_sales = (
        sales_df.set_index("InvoiceDate")
        .resample("MS")["Revenue"]
        .sum()
        .reset_index()
    )

    fig1 = px.line(
        monthly_sales,
        x="InvoiceDate",
        y="Revenue",
        markers=True,
        title="Monthly Revenue",
        template="plotly_dark"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # Top countries by revenue
    st.subheader("Top 10 Countries by Revenue")

    country_sales = (
        sales_df.groupby("Country")["Revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig2 = px.bar(
        country_sales,
        x="Country",
        y="Revenue",
        title="Country-wise Revenue",
        template="plotly_dark"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Top products by revenue
    st.subheader("Top 10 Products by Revenue")

    product_sales = (
        sales_df.groupby("Description")["Revenue"]
        .sum()
        .nlargest(10)
        .reset_index()
    )

    fig3 = px.bar(
        product_sales,
        x="Revenue",
        y="Description",
        orientation="h",
        title="Top Products",
        template="plotly_dark"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # Revenue distribution
    st.subheader("Revenue Distribution")

    fig4 = px.histogram(
        sales_df,
        x="Revenue",
        nbins=50,
        title="Distribution of Revenue",
        template="plotly_dark"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # Monthly sales summary
    st.subheader("Monthly Sales Summary")

    monthly_summary = monthly_sales.copy()
    monthly_summary["Month"] = monthly_summary["InvoiceDate"].dt.strftime("%b %Y")
    monthly_summary = monthly_summary[["Month", "Revenue"]]

    st.dataframe(monthly_summary, use_container_width=True)


# Regression Page
elif page == "Regression":

    import joblib
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import numpy as np

    st.title("Revenue Prediction - Regression")
    st.write("Monthly revenue prediction using machine learning models.")

    # Load saved regression models
    @st.cache_resource
    def load_regression_models():
        return joblib.load("models/regression_models.joblib")

    regression_models = load_regression_models()

    # Prepare monthly revenue data
    reg_df = df.copy()
    reg_df["InvoiceDate"] = pd.to_datetime(reg_df["InvoiceDate"])

    monthly_data = (
        reg_df.set_index("InvoiceDate")
        .resample("MS")["Revenue"]
        .sum()
        .reset_index()
    )

    monthly_data["Month_Index"] = range(len(monthly_data))

    # Chronological test data
    split_index = int(len(monthly_data) * 0.8)
    test_data = monthly_data.iloc[split_index:]

    X_test = test_data[["Month_Index"]]
    y_test = test_data["Revenue"]

    # Model selection
    model_name = st.selectbox(
        "Select Regression Model",
        list(regression_models.keys())
    )

    model = regression_models[model_name]

    # Generate predictions
    predictions = model.predict(X_test)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("MAE", f"£{mae:,.2f}")

    with col2:
        st.metric("RMSE", f"£{rmse:,.2f}")

    with col3:
        st.metric("R² Score", f"{r2:.4f}")

    st.markdown("---")

    # Actual vs predicted chart
    st.subheader("Actual vs Predicted Revenue")

    comparison = pd.DataFrame({
        "Month": test_data["InvoiceDate"].dt.strftime("%b %Y"),
        "Actual Revenue": y_test.values,
        "Predicted Revenue": predictions
    })

    fig = px.line(
        comparison,
        x="Month",
        y=["Actual Revenue", "Predicted Revenue"],
        markers=True,
        title="Actual vs Predicted Monthly Revenue",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Prediction comparison table
    st.subheader("Prediction Results")
    st.dataframe(comparison, use_container_width=True)



# Classification Page

elif page == "Classification":

    st.title("Sales Category Prediction - Classification")
    st.write("Performance comparison of classification algorithms.")

    # Load saved comparison results
    comparison_df = pd.read_csv(
        "data/classification_model_comparison.csv"
    )

    st.subheader("Model Performance Comparison")

    st.dataframe(
        comparison_df,
        use_container_width=True
    )

    # Identify numeric performance metrics
    numeric_columns = comparison_df.select_dtypes(
        include="number"
    ).columns.tolist()

    if numeric_columns:

        st.subheader("Classification Performance Chart")

        fig = px.bar(
            comparison_df,
            x=comparison_df.columns[0],
            y=numeric_columns,
            barmode="group",
            title="Classification Model Comparison",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

    # Display selected model results
    st.subheader("Individual Model Results")

    selected_model = st.selectbox(
        "Select Classification Model",
        comparison_df.iloc[:, 0].astype(str).tolist()
    )

    selected_result = comparison_df[
        comparison_df.iloc[:, 0].astype(str) == selected_model
    ]

    st.dataframe(
        selected_result,
        use_container_width=True
    )

    st.info(
        "This page displays the previously evaluated classification "
        "results. Live predictions are not enabled."
    )


# Market Basket Analysis Page

elif page == "Market Basket Analysis":

    st.title("Market Basket Analysis")
    st.write("Discover product associations using the Apriori algorithm.")

    # Load Apriori results
    frequent_items = pd.read_csv("data/frequent_itemsets.csv")
    association_rules = pd.read_csv("data/association_rules.csv")
    recommendations = pd.read_csv("data/product_recommendations.csv")

    # Key metrics
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Frequent Itemsets", f"{len(frequent_items):,}")

    with col2:
        st.metric("Association Rules", f"{len(association_rules):,}")

    st.markdown("---")

    # Frequent itemsets
    st.subheader("Frequent Itemsets")
    st.dataframe(frequent_items.head(20), use_container_width=True)

    st.markdown("---")

    # Association rules
    st.subheader("Association Rules")

    st.dataframe(
        association_rules.sort_values(
            by="lift",
            ascending=False
        ).head(20),
        use_container_width=True
    )

    # Top rules by lift
    st.subheader("Top 10 Rules by Lift")

    top_rules = association_rules.nlargest(10, "lift").copy()

    top_rules["Rule"] = (
        top_rules["If Customer Buys"].astype(str)
        + " → "
        + top_rules["Recommend"].astype(str)
    )

    fig = px.bar(
        top_rules,
        x="lift",
        y="Rule",
        orientation="h",
        title="Top Association Rules",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    # Product recommendations
    st.subheader("Product Recommendations")

    st.dataframe(
        recommendations.head(20),
        use_container_width=True
    )

    # Download association rules
    st.download_button(
        "Download Association Rules",
        association_rules.to_csv(index=False).encode("utf-8"),
        "association_rules.csv",
        "text/csv"
    )





# Customer Segmentation Page

elif page == "Customer Segmentation":

    st.title("Customer Segmentation")
    st.write("Customer grouping using the K-Means clustering algorithm.")

    # Load segmentation results
    customers = pd.read_csv("data/customer_segmentation.csv")
    cluster_summary = pd.read_csv("data/customer_cluster_summary.csv")

    # Key metrics
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Customers", f"{len(customers):,}")

    with col2:
        st.metric(
            "Total Clusters",
            customers["Cluster"].nunique()
        )

    st.markdown("---")

    # Cluster distribution
    st.subheader("Customer Cluster Distribution")

    cluster_counts = (
        customers["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_counts.columns = ["Cluster", "Customers"]

    fig1 = px.pie(
        cluster_counts,
        names="Cluster",
        values="Customers",
        title="Customer Distribution Across Clusters",
        template="plotly_dark"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # Cluster summary
    st.subheader("Cluster-wise Summary")

    st.dataframe(
        cluster_summary,
        use_container_width=True
    )

    st.markdown("---")

    # RFM data
    st.subheader("RFM Customer Analysis")

    rfm_columns = [
        col for col in ["Recency", "Frequency", "Monetary"]
        if col in customers.columns
    ]

    if rfm_columns:
        st.dataframe(
            customers[rfm_columns + ["Cluster"]].head(20),
            use_container_width=True
        )

        if len(rfm_columns) >= 2:
            fig2 = px.scatter(
                customers,
                x=rfm_columns[0],
                y=rfm_columns[1],
                color="Cluster",
                title="Customer Segments",
                template="plotly_dark"
            )

            st.plotly_chart(fig2, use_container_width=True)

    # Download segmentation results
    st.download_button(
        "Download Customer Segmentation",
        customers.to_csv(index=False).encode("utf-8"),
        "customer_segmentation.csv",
        "text/csv"
    )



# Data Warehouse Page

elif page == "Data Warehouse":

    from sqlalchemy import create_engine, URL, text, inspect

    st.title("Data Warehouse")
    st.write("Explore Star, Snowflake and Fact Constellation schemas.")

    # Database connection
    @st.cache_resource
    def get_dw_engine(host, port, database, username, password):
        db_url = URL.create(
            "postgresql+psycopg2",
            username=username,
            password=password,
            host=host,
            port=int(port),
            database=database
        )
        return create_engine(db_url)

    # Connection form
    st.subheader("PostgreSQL Connection")

    with st.form("dw_connection_form"):

        host = st.text_input("Host", value="localhost")
        port = st.text_input("Port", value="5432")
        database = st.text_input("Database Name")
        username = st.text_input("Username", value="postgres")
        password = st.text_input("Password", type="password")

        connect_button = st.form_submit_button("Connect to Database")

    if connect_button:

        if not database or not username or not password:
            st.warning("Enter database name, username and password.")

        else:
            try:
                engine = get_dw_engine(
                    host, port, database, username, password
                )

                with engine.connect() as connection:
                    connection.execute(text("SELECT 1"))

                st.session_state["dw_config"] = {
                    "host": host,
                    "port": port,
                    "database": database,
                    "username": username,
                    "password": password
                }

                st.success("PostgreSQL connected successfully!")

            except Exception as error:
                st.error(f"Connection failed: {error}")

    # Schema exploration
    if "dw_config" in st.session_state:

        config = st.session_state["dw_config"]

        try:
            engine = get_dw_engine(
                config["host"],
                config["port"],
                config["database"],
                config["username"],
                config["password"]
            )

            inspector = inspect(engine)

            # Select warehouse schema
            st.markdown("---")
            st.subheader("Warehouse Schema Selection")

            schemas = ["public", "snowflake", "constellation"]

            schema_labels = {
                "public": "Star Schema",
                "snowflake": "Snowflake Schema",
                "constellation": "Fact Constellation Schema"
            }

            selected_schema = st.selectbox(
                "Select Schema",
                schemas,
                format_func=lambda x: schema_labels[x]
            )

            # Load tables from selected schema
            tables = inspector.get_table_names(schema=selected_schema)

            st.markdown("---")
            st.subheader(schema_labels[selected_schema])

            if tables:

                st.success(f"{len(tables)} tables found.")

                selected_table = st.selectbox(
                    "Select Table",
                    tables
                )

                # Read selected table
                with engine.connect() as connection:

                    total_rows = connection.execute(
                        text(
                            f'SELECT COUNT(*) FROM "{selected_schema}"."{selected_table}"'
                        )
                    ).scalar()

                    table_data = pd.read_sql_query(
                        text(
                            f'SELECT * FROM "{selected_schema}"."{selected_table}" LIMIT 100'
                        ),
                        connection
                    )

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("Total Records", f"{total_rows:,}")

                with col2:
                    st.metric("Total Columns", len(table_data.columns))

                st.subheader(f"Table Preview: {selected_table}")

                st.dataframe(
                    table_data,
                    use_container_width=True
                )

                # Download selected table
                st.download_button(
                    "Download Table Data",
                    table_data.to_csv(index=False).encode("utf-8"),
                    f"{selected_schema}_{selected_table}.csv",
                    "text/csv"
                )

            else:
                st.warning("No tables found in this schema.")

        except Exception as error:
            st.error(f"Unable to load schema: {error}")


elif page == "OLAP Analysis":
    st.title("OLAP Analysis")
    st.write("Explore sales data using Roll-up, Drill-down, Slice and Dice operations.")

    config = st.session_state.get("dw_config")

    if not config:
        st.warning("Please connect to PostgreSQL from the Data Warehouse page first.")
    else:
        try:
            engine = get_dw_engine(
                config["host"],
                config["port"],
                config["database"],
                config["username"],
                config["password"]
            )

            # Load monthly sales data from the Data Mart
            olap_df = pd.read_sql(
                'SELECT * FROM sales_mart.monthly_sales',
                engine
            )

            if olap_df.empty:
                st.warning("No sales records found.")
            else:
                st.subheader("OLAP Dataset")
                st.dataframe(olap_df, use_container_width=True)

                # Select filters for Slice and Dice
                st.subheader("Slice and Dice Analysis")

                years = sorted(olap_df["year"].dropna().unique().tolist())
                countries = sorted(olap_df["country_name"].dropna().unique().tolist())

                selected_year = st.selectbox("Select Year", ["All"] + years)
                selected_country = st.selectbox(
                    "Select Country", ["All"] + countries
                )

                filtered_df = olap_df.copy()

                if selected_year != "All":
                    filtered_df = filtered_df[
                        filtered_df["year"] == selected_year
                    ]

                if selected_country != "All":
                    filtered_df = filtered_df[
                        filtered_df["country_name"] == selected_country
                    ]

                st.subheader("Filtered Sales Records")
                st.dataframe(filtered_df, use_container_width=True)

                # Select measure for OLAP analysis
                measure = st.selectbox(
                    "Select Sales Measure",
                    ["total_revenue", "total_quantity", "total_invoices",
                     "total_customers"]
                )

                # Roll-up: Aggregate sales by year
                st.subheader("Roll-up: Year-wise Analysis")
                rollup = filtered_df.groupby("year", as_index=False)[
                    measure
                ].sum()

                st.dataframe(rollup, use_container_width=True)

                fig1 = px.bar(
                    rollup,
                    x="year",
                    y=measure,
                    title=f"Year-wise {measure}",
                    template="plotly_dark"
                )
                st.plotly_chart(fig1, use_container_width=True)

                # Drill-down: Monthly sales analysis
                st.subheader("Drill-down: Month-wise Analysis")
                drilldown = filtered_df.groupby(
                    ["year", "month_name"], as_index=False
                )[measure].sum()

                st.dataframe(drilldown, use_container_width=True)

                fig2 = px.bar(
                    drilldown,
                    x="month_name",
                    y=measure,
                    color="year",
                    title=f"Monthly {measure} Analysis",
                    template="plotly_dark"
                )
                st.plotly_chart(fig2, use_container_width=True)

                # Country-wise comparison
                st.subheader("Country-wise Sales Comparison")
                country_analysis = filtered_df.groupby(
                    "country_name", as_index=False
                )[measure].sum().sort_values(
                    measure, ascending=False
                ).head(10)

                fig3 = px.bar(
                    country_analysis,
                    x="country_name",
                    y=measure,
                    title=f"Top 10 Countries by {measure}",
                    template="plotly_dark"
                )
                st.plotly_chart(fig3, use_container_width=True)

                # Download filtered OLAP results
                st.download_button(
                    "Download OLAP Results",
                    filtered_df.to_csv(index=False),
                    "olap_analysis.csv",
                    "text/csv"
                )

        except Exception as e:
            st.error(f"OLAP Analysis Error: {e}")




elif page == "Data Mart":
    st.title("RetailSphere - Data Mart")
    st.write("Explore summarized business data stored in PostgreSQL.")

    config = st.session_state.get("dw_config")

    if not config:
        st.warning(
            "Please connect to PostgreSQL from the Data Warehouse page first."
        )
    else:
        try:
            # Connect to PostgreSQL
            engine = get_dw_engine(
                config["host"],
                config["port"],
                config["database"],
                config["username"],
                config["password"]
            )

            # Load Data Mart tables
            monthly_df = pd.read_sql(
                "SELECT * FROM sales_mart.monthly_sales",
                engine
            )

            customer_df = pd.read_sql(
                "SELECT * FROM sales_mart.customer_summary",
                engine
            )

            # Monthly Sales Data Mart
            st.subheader("Monthly Sales Data Mart")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Records",
                len(monthly_df)
            )

            col2.metric(
                "Total Revenue",
                f"£{monthly_df['total_revenue'].sum():,.2f}"
            )

            col3.metric(
                "Total Invoices",
                f"{monthly_df['total_invoices'].sum():,.0f}"
            )

            st.dataframe(
                monthly_df,
                use_container_width=True
            )

            # Monthly Revenue Trend
            st.subheader("Monthly Revenue Analysis")

            monthly_chart = monthly_df.copy()

            monthly_chart["Period"] = (
                monthly_chart["year"].astype(str)
                + "-"
                + monthly_chart["month"].astype(str).str.zfill(2)
            )

            monthly_chart = monthly_chart.groupby(
                "Period",
                as_index=False
            )["total_revenue"].sum().sort_values("Period")

            fig1 = px.line(
                monthly_chart,
                x="Period",
                y="total_revenue",
                markers=True,
                title="Monthly Revenue Trend",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig1,
                use_container_width=True
            )

            # Download Monthly Sales Data
            st.download_button(
                "Download Monthly Sales Data",
                monthly_df.to_csv(index=False),
                "monthly_sales_mart.csv",
                "text/csv"
            )

            st.divider()

            # Customer Summary Data Mart
            st.subheader("Customer Summary Data Mart")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Customers",
                len(customer_df)
            )

            col2.metric(
                "Total Customer Spending",
                f"£{customer_df['total_spent'].sum():,.2f}"
            )

            col3.metric(
                "Average Order Value",
                f"£{customer_df['average_order_value'].mean():,.2f}"
            )

            # Customer Summary Table
            st.subheader("Customer Summary")

            st.dataframe(
                customer_df.sort_values(
                    "total_spent",
                    ascending=False
                ),
                use_container_width=True
            )

            # Top 10 Customers by Spending
            st.subheader("Top 10 Customers by Spending")

            top_customers = customer_df.nlargest(
                10,
                "total_spent"
            ).copy()

            top_customers["Customer"] = (
                top_customers["customer_key"].astype(str)
            )

            fig2 = px.bar(
                top_customers,
                x="total_spent",
                y="Customer",
                orientation="h",
                text="total_spent",
                title="Top 10 Customers by Total Spending",
                template="plotly_dark"
            )

            fig2.update_layout(
                yaxis={"categoryorder": "total ascending"},
                xaxis_title="Total Spending (£)",
                yaxis_title="Customer ID"
            )

            st.plotly_chart(
                fig2,
                use_container_width=True
            )

            # Download Customer Summary
            st.download_button(
                "Download Customer Summary",
                customer_df.to_csv(index=False),
                "customer_summary_mart.csv",
                "text/csv"
            )

        except Exception as e:
            st.error(f"Data Mart Error: {e}")


# Other pages: placeholders for upcoming implementation
else:
    st.title(page)
    st.info(f"The {page} module will be implemented in the next steps.")

    st.write("""
    This section will display the corresponding analysis,
    visualizations and project results.
    """)


# Footer
st.markdown("---")
st.caption("RetailSphere | E-Commerce Analytics Platform")
