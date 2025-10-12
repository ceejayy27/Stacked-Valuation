import numpy as np
import pandas as pd
import matplotlib.pyplot as plt  # Optional for plotting
import yfinance as yf  # For fetching stock data from Yahoo Finance, which sources from SEC filings
import requests
import json
import streamlit as st  # Added for web app functionality

# =====================================
# Input Section: Adjust these variables as needed (defaults will be overridden by fetched data where possible)
# =====================================

# Projection assumptions (these may remain defaults or be estimated)
projection_years = 5  # Number of explicit projection years (e.g., 5-10)
depreciation_rate = 0.05  # Depreciation as % of revenue (estimated or fetched)
capex_rate = 0.06  # Capex as % of revenue (estimated or fetched)
nwc_rate = 0.02  # Delta NWC as % of revenue change (estimated or fetched)
perpetual_growth = 0.02  # Perpetual growth rate for terminal value
high_growth_years = 5  # Number of high growth years for DDM
stable_growth_rate = 0.03  # Stable growth rate for dividends
risk_free_rate = 0.04  # Risk-free rate for WACC calculation
equity_premium = 0.05  # Equity risk premium for cost of equity
debt_growth_rate = 0.00  # Annual growth rate for debt in projections (0 means no new debt)


# =====================================
# Functions for each model (updated for FCFF and FCFE)
# =====================================

def calculate_and_project_fcf(revenue_last, ebit_margin, tax_rate, depreciation_last, capex_last, delta_nwc_last,
                              revenue_growth_rate, depreciation_rate, capex_rate, nwc_rate, projection_years,
                              interest_last, delta_debt_last, total_debt_last, cost_debt, debt_growth_rate):
    """
    Calculates FCFF and FCFE for the last year and projects for future years.
    Assumptions:
    - EBIT = revenue * ebit_margin (constant margin)
    - Depreciation = revenue * depreciation_rate (after year 0)
    - Capex = revenue * capex_rate (after year 0)
    - Delta NWC = revenue_change * nwc_rate (after year 0)
    - Interest = current_debt * cost_debt (after year 0)
    - Delta Debt = next_debt - current_debt, with debt growing at debt_growth_rate
    Formula: FCFF = EBIT * (1 - tax_rate) + depreciation - capex - delta_nwc
    FCFE = FCFF - interest * (1 - tax_rate) + delta_debt
    Returns a Pandas DataFrame with years, FCFF, and FCFE values.
    """
    # Calculate last year's (Year 0) values
    ebit_last = revenue_last * ebit_margin
    fcff_last = ebit_last * (1 - tax_rate) + depreciation_last - capex_last - delta_nwc_last
    fcfe_last = fcff_last - interest_last * (1 - tax_rate) + delta_debt_last

    # Initialize lists
    years = [0]
    revenues = [revenue_last]
    ebots = [ebit_last]
    depreciations = [depreciation_last]
    capexes = [capex_last]
    delta_nwcs = [delta_nwc_last]
    interests = [interest_last]
    delta_debts = [delta_debt_last]
    fcffs = [fcff_last]
    fcfes = [fcfe_last]

    # Project future years
    current_revenue = revenue_last
    current_debt = total_debt_last
    for year in range(1, projection_years + 1):
        next_revenue = current_revenue * (1 + revenue_growth_rate)
        revenue_change = next_revenue - current_revenue
        ebit = next_revenue * ebit_margin
        depreciation = next_revenue * depreciation_rate
        capex = next_revenue * capex_rate
        delta_nwc = revenue_change * nwc_rate
        next_debt = current_debt * (1 + debt_growth_rate)
        delta_debt = next_debt - current_debt
        interest = current_debt * cost_debt

        fcff = ebit * (1 - tax_rate) + depreciation - capex - delta_nwc
        fcfe = fcff - interest * (1 - tax_rate) + delta_debt

        years.append(year)
        revenues.append(next_revenue)
        ebots.append(ebit)
        depreciations.append(depreciation)
        capexes.append(capex)
        delta_nwcs.append(delta_nwc)
        interests.append(interest)
        delta_debts.append(delta_debt)
        fcffs.append(fcff)
        fcfes.append(fcfe)

        current_revenue = next_revenue
        current_debt = next_debt

    # Create DataFrame
    df = pd.DataFrame({
        'Year': years,
        'Revenue': revenues,
        'EBIT': ebots,
        'Depreciation': depreciations,
        'Capex': capexes,
        'Delta NWC': delta_nwcs,
        'Interest': interests,
        'Delta Debt': delta_debts,
        'FCFF': fcffs,
        'FCFE': fcfes
    })

    return df


def dcf_valuation(fcf_df, wacc, cost_of_equity, perpetual_growth, net_debt, shares_outstanding, projection_years):
    """
    Performs DCF analysis using projected FCFF and FCFE.
    - For FCFF: Discounts to get EV, then Equity = EV - net_debt
    - For FCFE: Discounts to get Equity directly
    Handles edge case: if perpetual_growth >= discount rate, raises warning and sets TV to 0.
    Returns fcff_intrinsic_price, fcfe_intrinsic_price, and DataFrames for PVs.
    """
    fcffs = fcf_df['FCFF'].values[1:]  # from Year 1 onwards
    fcfes = fcf_df['FCFE'].values[1:]
    fcff_last = fcffs[-1]
    fcfe_last = fcfes[-1]

    # FCFF TV
    if perpetual_growth >= wacc:
        st.warning("Warning: Perpetual growth rate exceeds or equals WACC. FCFF Terminal value set to 0.")
        tv_fcff = 0
    else:
        tv_fcff = fcff_last * (1 + perpetual_growth) / (wacc - perpetual_growth)

    # FCFE TV
    if perpetual_growth >= cost_of_equity:
        st.warning("Warning: Perpetual growth rate exceeds or equals cost of equity. FCFE Terminal value set to 0.")
        tv_fcfe = 0
    else:
        tv_fcfe = fcfe_last * (1 + perpetual_growth) / (cost_of_equity - perpetual_growth)

    # Discount factors for WACC and cost_of_equity
    discount_factors_wacc = [(1 + wacc) ** (i + 1) for i in range(projection_years)]
    discount_factors_equity = [(1 + cost_of_equity) ** (i + 1) for i in range(projection_years)]

    # PV for FCFF
    pv_fcffs = fcffs / np.array(discount_factors_wacc)
    pv_tv_fcff = tv_fcff / (1 + wacc) ** projection_years
    enterprise_value = pv_fcffs.sum() + pv_tv_fcff
    equity_value_fcff = enterprise_value - net_debt
    fcff_intrinsic_price = equity_value_fcff / shares_outstanding if shares_outstanding != 0 else 0

    # PV for FCFE
    pv_fcfes = fcfes / np.array(discount_factors_equity)
    pv_tv_fcfe = tv_fcfe / (1 + cost_of_equity) ** projection_years
    equity_value_fcfe = pv_fcfes.sum() + pv_tv_fcfe
    fcfe_intrinsic_price = equity_value_fcfe / shares_outstanding if shares_outstanding != 0 else 0

    # DataFrames for transparency
    years = list(range(1, projection_years + 1))
    df_fcff = pd.DataFrame({
        'Year': years,
        'FCFF': fcffs,
        'Discount Factor': discount_factors_wacc,
        'PV FCFF': pv_fcffs
    })
    df_fcff.loc[len(df_fcff)] = ['Terminal', tv_fcff, (1 + wacc) ** projection_years, pv_tv_fcff]

    df_fcfe = pd.DataFrame({
        'Year': years,
        'FCFE': fcfes,
        'Discount Factor': discount_factors_equity,
        'PV FCFE': pv_fcfes
    })
    df_fcfe.loc[len(df_fcfe)] = ['Terminal', tv_fcfe, (1 + cost_of_equity) ** projection_years, pv_tv_fcfe]

    return fcff_intrinsic_price, fcfe_intrinsic_price, df_fcff, df_fcfe


def ddm_valuation(current_dividend, high_growth_rate, stable_growth_rate, cost_of_equity, high_growth_years,
                  perpetual_growth):
    """
    Implements two-stage Dividend Discount Model (DDM).
    - High growth phase: Projects dividends for high_growth_years with high_growth_rate
    - Stable phase: Uses Gordon Growth Model for terminal value: TV = D_last * (1 + perpetual_growth) / (cost_of_equity - perpetual_growth)
    - Discounts all back to PV and sums to get intrinsic price.
    Also supports single-stage (Gordon) if high_growth_years = 0 or high_growth_rate = stable_growth_rate.
    Handles edge cases: if growth > cost_of_equity, raises warning.
    Returns intrinsic_price and a DataFrame with dividends and PVs.
    """
    if perpetual_growth >= cost_of_equity:
        st.warning("Warning: Perpetual growth rate exceeds or equals cost of equity. Valuation may be invalid.")

    if high_growth_rate >= cost_of_equity:
        st.warning("Warning: High growth rate exceeds or equals cost of equity in some periods.")

    # Project high growth dividends
    dividends = []
    current_div = current_dividend
    for year in range(1, high_growth_years + 1):
        next_div = current_div * (1 + high_growth_rate)
        dividends.append(next_div)
        current_div = next_div

    # Terminal dividend (D_{n+1} for Gordon)
    div_last = dividends[-1] if dividends else current_dividend * (1 + perpetual_growth)
    tv = div_last * (1 + perpetual_growth) / (cost_of_equity - perpetual_growth) if (cost_of_equity - perpetual_growth) != 0 else 0

    # Discount factors
    discount_factors = [(1 + cost_of_equity) ** year for year in range(1, high_growth_years + 1)]

    # PV of high growth dividends
    pv_divs = np.array(dividends) / np.array(discount_factors)

    # PV of TV
    pv_tv = tv / (1 + cost_of_equity) ** high_growth_years

    # Intrinsic price
    intrinsic_price = pv_divs.sum() + pv_tv

    # Create DataFrame
    years = list(range(1, high_growth_years + 1))
    df = pd.DataFrame({
        'Year': years,
        'Dividend': dividends,
        'Discount Factor': discount_factors,
        'PV Dividend': pv_divs
    })
    df.loc[len(df)] = ['Terminal', tv, (1 + cost_of_equity) ** high_growth_years, pv_tv]

    return intrinsic_price, df


# =====================================
# Optional Plotting Function (updated for FCFE)
# =====================================

def plot_projections(fcf_df, dcf_fcff_df, dcf_fcfe_df, ddm_df):
    """
    Plots projected FCFs, PVs from DCF (FCFF and FCFE), and Dividends from DDM.
    Requires Matplotlib.
    """
    fig, axs = plt.subplots(4, 1, figsize=(10, 20))

    # FCF Plot (FCFF and FCFE)
    width = 0.35
    years = fcf_df['Year']
    axs[0].bar(years - width/2, fcf_df['FCFF'], width, label='FCFF')
    axs[0].bar(years + width/2, fcf_df['FCFE'], width, label='FCFE', alpha=0.5)
    axs[0].set_title('Projected Free Cash Flows')
    axs[0].set_xlabel('Year')
    axs[0].set_ylabel('FCF (millions USD)')
    axs[0].legend()

    # Add data labels for FCF plot
    for i, val in enumerate(fcf_df['FCFF']):
        axs[0].text(years[i] - width/2, val, f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top')
    for i, val in enumerate(fcf_df['FCFE']):
        axs[0].text(years[i] + width/2, val, f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top')

    # DCF PV FCFF Plot
    dcf_explicit = dcf_fcff_df[dcf_fcff_df['Year'] != 'Terminal']
    axs[1].bar(dcf_explicit['Year'], dcf_explicit['PV FCFF'])
    tv_bar = axs[1].bar(projection_years + 1, dcf_fcff_df[dcf_fcff_df['Year'] == 'Terminal']['PV FCFF'].values[0],
               color='orange', label='PV TV')
    axs[1].set_title('Discounted Cash Flows (PV FCFF) (in millions USD)')
    axs[1].set_xlabel('Year')
    axs[1].set_ylabel('PV (millions USD)')
    axs[1].legend()

    # Add data labels for PV FCFF
    for i, val in enumerate(dcf_explicit['PV FCFF']):
        axs[1].text(dcf_explicit['Year'][i], val, f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top')
    tv_val = dcf_fcff_df[dcf_fcff_df['Year'] == 'Terminal']['PV FCFF'].values[0]
    axs[1].text(projection_years + 1, tv_val, f'{tv_val:.2f}', ha='center', va='bottom' if tv_val >= 0 else 'top')

    # DCF PV FCFE Plot
    dcf_explicit = dcf_fcfe_df[dcf_fcfe_df['Year'] != 'Terminal']
    axs[2].bar(dcf_explicit['Year'], dcf_explicit['PV FCFE'])
    tv_bar = axs[2].bar(projection_years + 1, dcf_fcfe_df[dcf_fcfe_df['Year'] == 'Terminal']['PV FCFE'].values[0],
               color='orange', label='PV TV')
    axs[2].set_title('Discounted Cash Flows (PV FCFE) (in millions USD)')
    axs[2].set_xlabel('Year')
    axs[2].set_ylabel('PV (millions USD)')
    axs[2].legend()

    # Add data labels for PV FCFE
    for i, val in enumerate(dcf_explicit['PV FCFE']):
        axs[2].text(dcf_explicit['Year'][i], val, f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top')
    tv_val = dcf_fcfe_df[dcf_fcfe_df['Year'] == 'Terminal']['PV FCFE'].values[0]
    axs[2].text(projection_years + 1, tv_val, f'{tv_val:.2f}', ha='center', va='bottom' if tv_val >= 0 else 'top')

    # DDM Plot
    ddm_explicit = ddm_df[ddm_df['Year'] != 'Terminal']
    axs[3].bar(ddm_explicit['Year'], ddm_explicit['PV Dividend'])
    tv_bar = axs[3].bar(high_growth_years + 1, ddm_df[ddm_df['Year'] == 'Terminal']['PV Dividend'].values[0], color='orange',
               label='PV TV')
    axs[3].set_title('Discounted Dividends (PV) (in USD per share)')
    axs[3].set_xlabel('Year')
    axs[3].set_ylabel('PV (USD per share)')
    axs[3].legend()

    # Add data labels for DDM
    for i, val in enumerate(ddm_explicit['PV Dividend']):
        axs[3].text(ddm_explicit['Year'][i], val, f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top')
    tv_val = ddm_df[ddm_df['Year'] == 'Terminal']['PV Dividend'].values[0]
    axs[3].text(high_growth_years + 1, tv_val, f'{tv_val:.2f}', ha='center', va='bottom' if tv_val >= 0 else 'top')

    plt.tight_layout()
    return fig


# =====================================
# Function to Fetch Data from yfinance (unchanged)
# =====================================

def get_cik(ticker):
    url = "https://www.sec.gov/files/company_tickers.json"
    headers = {'User-Agent': 'Grok grok@x.ai'}  # Replace with your email
    resp = requests.get(url, headers=headers)
    if resp.status_code == 200:
        tickers = resp.json()
        for val in tickers.values():
            if val['ticker'].upper() == ticker.upper():
                return str(val['cik_str']).zfill(10)
    return None


def fetch_stock_data(ticker):
    """
    Fetches financial data prioritizing SEC EDGAR API, fallback to yfinance.
    All financials in millions.
    """
    headers = {'User-Agent': 'Grok grok@x.ai'}  # Replace with your email
    cik = get_cik(ticker)
    sec_success = True  # Assume success unless critical failure
    if cik:
        facts_url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
        try:
            resp = requests.get(facts_url, headers=headers)
            if resp.status_code == 200:
                facts = resp.json()['facts']
                # Expanded tags for better coverage
                revenue_tags = ['RevenueFromContractWithCustomerExcludingAssessedTax', 'Revenues', 'SalesRevenueNet',
                                'OperatingRevenues', 'SalesRevenueGoodsNet', 'NetSalesRevenue']
                ebit_tags = ['OperatingIncomeLoss', 'ProfitLossFromOperatingActivities']
                dep_tags = ['DepreciationDepletionAndAmortization', 'Depreciation', 'AmortizationExpense']
                capex_tags = ['PaymentsToAcquirePropertyPlantAndEquipment', 'PaymentsToAcquireProductiveAssets']
                interest_tags = ['InterestExpense', 'InterestExpenseDebt']
                tax_provision_tags = ['IncomeTaxExpenseBenefit']
                pretax_tags = [
                    'IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest',
                    'IncomeLossFromContinuingOperationsBeforeIncomeTaxes']
                current_assets_tags = ['AssetsCurrent']
                current_liab_tags = ['LiabilitiesCurrent']
                cash_tags = ['CashAndCashEquivalentsAtCarryingValue', 'CashCashEquivalentsAndShortTermInvestments']
                long_debt_tags = ['LongTermDebtNoncurrent', 'LongTermDebt', 'LongTermDebtAndCapitalLeaseObligations']
                short_debt_tags = ['DebtCurrent', 'ShortTermBorrowings', 'CurrentDebtAndCapitalLeaseObligation',
                                   'ShortTermDebt']
                net_income_tags = ['NetIncomeLoss', 'ProfitLoss']  # For EBIT calculation

                def get_latest_flow(tag, unit='USD'):
                    for section in ['us-gaap', 'ifrs-full']:
                        if section in facts and tag in facts[section]:
                            entries = facts[section][tag]['units'].get(unit, [])
                            annual = [e for e in entries if e.get('fp') == 'FY' and e.get('form') in ['10-K', '20-F']]
                            if annual:
                                annual.sort(key=lambda x: x.get('end', ''), reverse=True)
                                return annual[0]['val']
                    return None

                def get_prev_flow(tag, unit='USD'):
                    for section in ['us-gaap', 'ifrs-full']:
                        if section in facts and tag in facts[section]:
                            entries = facts[section][tag]['units'].get(unit, [])
                            annual = [e for e in entries if e.get('fp') == 'FY' and e.get('form') in ['10-K', '20-F']]
                            if len(annual) >= 2:
                                annual.sort(key=lambda x: x.get('end', ''), reverse=True)
                                return annual[1]['val']
                    return None

                def get_latest_balance(tag, unit='USD'):
                    for section in ['us-gaap', 'ifrs-full']:
                        if section in facts and tag in facts[section]:
                            entries = facts[section][tag]['units'].get(unit, [])
                            annual = [e for e in entries if
                                      e.get('form') in ['10-K', '20-F'] and 'end' in e and 'start' not in e]
                            if annual:
                                annual.sort(key=lambda x: x['end'], reverse=True)
                                return annual[0]['val']
                    return None

                def get_prev_balance(tag, unit='USD'):
                    for section in ['us-gaap', 'ifrs-full']:
                        if section in facts and tag in facts[section]:
                            entries = facts[section][tag]['units'].get(unit, [])
                            annual = [e for e in entries if
                                      e.get('form') in ['10-K', '20-F'] and 'end' in e and 'start' not in e]
                            if len(annual) >= 2:
                                annual.sort(key=lambda x: x['end'], reverse=True)
                                return annual[1]['val']
                    return None

                # Fetch data from SEC
                revenue_last = None
                for tag in revenue_tags:
                    revenue_last = get_latest_flow(tag)
                    if revenue_last is not None:
                        revenue_tag = tag
                        break
                if revenue_last is None:
                    st.warning(f"No revenue tag found for {ticker} in SEC data. Using default.")
                    revenue_last = 1000.0
                    sec_success = False  # Partial failure
                else:
                    revenue_last /= 1e6  # Normalize to millions USD
                revenue_prev = get_prev_flow(revenue_tag) if revenue_last is not None else None
                if revenue_prev is not None:
                    revenue_prev /= 1e6
                if revenue_prev is None:
                    revenue_prev = revenue_last / (1 + 0.05)

                ebit_last = None
                for tag in ebit_tags:
                    ebit_last = get_latest_flow(tag)
                    if ebit_last is not None:
                        break
                if ebit_last is not None:
                    ebit_last /= 1e6
                if ebit_last is None:
                    # Calculate EBIT ≈ NetIncome + Interest + Taxes
                    net_income = None
                    for tag in net_income_tags:
                        net_income = get_latest_flow(tag)
                        if net_income is not None:
                            break
                    if net_income is not None:
                        net_income /= 1e6
                    interest_last = None
                    for tag in interest_tags:
                        interest_last = get_latest_flow(tag)
                        if interest_last is not None:
                            break
                    if interest_last is not None:
                        interest_last /= 1e6
                    tax_provision = None
                    for tag in tax_provision_tags:
                        tax_provision = get_latest_flow(tag)
                        if tax_provision is not None:
                            break
                    if tax_provision is not None:
                        tax_provision /= 1e6
                    if net_income is not None and interest_last is not None and tax_provision is not None:
                        ebit_last = net_income + interest_last + tax_provision
                    else:
                        st.warning(f"Could not find or calculate EBIT for {ticker} in SEC data. Using default.")
                        ebit_last = revenue_last * 0.20
                        sec_success = False

                depreciation_last = None
                for tag in dep_tags:
                    depreciation_last = get_latest_flow(tag)
                    if depreciation_last is not None:
                        break
                if depreciation_last is not None:
                    depreciation_last /= 1e6
                if depreciation_last is None:
                    st.warning(f"No depreciation tag found for {ticker} in SEC data. Using default.")
                    depreciation_last = revenue_last * 0.05
                    sec_success = False

                capex_last = None
                for tag in capex_tags:
                    capex_last = get_latest_flow(tag)
                    if capex_last is not None:
                        break
                if capex_last is not None:
                    capex_last /= 1e6
                if capex_last is None:
                    st.warning(f"No capex tag found for {ticker} in SEC data. Using default.")
                    capex_last = revenue_last * 0.06
                    sec_success = False

                interest_last = None
                for tag in interest_tags:
                    interest_last = get_latest_flow(tag)
                    if interest_last is not None:
                        break
                if interest_last is not None:
                    interest_last /= 1e6
                if interest_last is None:
                    interest_last = 0

                tax_provision = None
                for tag in tax_provision_tags:
                    tax_provision = get_latest_flow(tag)
                    if tax_provision is not None:
                        break
                if tax_provision is not None:
                    tax_provision /= 1e6
                pretax_income = None
                for tag in pretax_tags:
                    pretax_income = get_latest_flow(tag)
                    if pretax_income is not None:
                        break
                if pretax_income is not None:
                    pretax_income /= 1e6
                tax_rate = tax_provision / pretax_income if pretax_income and tax_provision and pretax_income != 0 else 0.25

                current_assets = None
                for tag in current_assets_tags:
                    current_assets = get_latest_balance(tag)
                    if current_assets is not None:
                        ca_tag = tag
                        break
                if current_assets is not None:
                    current_assets /= 1e6
                if current_assets is None:
                    st.warning(f"No current assets tag found for {ticker} in SEC data. Using default.")
                    current_assets = 0
                    sec_success = False
                current_assets_prev = get_prev_balance(ca_tag) if current_assets else None
                if current_assets_prev is not None:
                    current_assets_prev /= 1e6

                current_liab = None
                for tag in current_liab_tags:
                    current_liab = get_latest_balance(tag)
                    if current_liab is not None:
                        cl_tag = tag
                        break
                if current_liab is not None:
                    current_liab /= 1e6
                if current_liab is None:
                    st.warning(f"No current liabilities tag found for {ticker} in SEC data. Using default.")
                    current_liab = 0
                    sec_success = False
                current_liab_prev = get_prev_balance(cl_tag) if current_liab else None
                if current_liab_prev is not None:
                    current_liab_prev /= 1e6

                cash = None
                for tag in cash_tags:
                    cash = get_latest_balance(tag)
                    if cash is not None:
                        break
                if cash is not None:
                    cash /= 1e6
                cash = cash or 0

                long_debt = None
                for tag in long_debt_tags:
                    long_debt = get_latest_balance(tag)
                    if long_debt is not None:
                        long_tag = tag
                        break
                if long_debt is not None:
                    long_debt /= 1e6
                long_debt_prev = get_prev_balance(long_tag) if long_debt else None
                if long_debt_prev is not None:
                    long_debt_prev /= 1e6

                short_debt = None
                for tag in short_debt_tags:
                    short_debt = get_latest_balance(tag)
                    if short_debt is not None:
                        short_tag = tag
                        break
                if short_debt is not None:
                    short_debt /= 1e6
                short_debt_prev = get_prev_balance(short_tag) if short_debt else None
                if short_debt_prev is not None:
                    short_debt_prev /= 1e6

                total_debt_last = (long_debt or 0) + (short_debt or 0)
                total_debt_prev = (long_debt_prev or 0) + (short_debt_prev or 0)
                delta_debt_last = total_debt_last - total_debt_prev

                delta_nwc_last = ((current_assets or 0) - (current_liab or 0)) - (
                            (current_assets_prev or 0) - (current_liab_prev or 0))

                net_debt = total_debt_last - cash

                ebit_margin = ebit_last / revenue_last if revenue_last != 0 else 0.20

                revenue_growth_rate = (
                                                  revenue_last - revenue_prev) / revenue_prev if revenue_prev and revenue_prev != 0 else 0.05

                depreciation_rate = depreciation_last / revenue_last if revenue_last != 0 else 0.05
                capex_rate = capex_last / revenue_last if revenue_last != 0 else 0.06
                revenue_change = revenue_last - revenue_prev if revenue_prev else revenue_last * revenue_growth_rate
                nwc_rate = delta_nwc_last / revenue_change if revenue_change != 0 else 0.02

                cost_debt = interest_last / total_debt_last if total_debt_last > 0 else 0.05

        except Exception as e:
            st.error(f"SEC EDGAR fetch failed: {e}. Falling back to yfinance.")
            sec_success = False

    if not sec_success:
        # Fallback to yfinance
        try:
            stock = yf.Ticker(ticker)
            info = stock.info

            income_stmt = stock.income_stmt
            balance_sheet = stock.balance_sheet
            cashflow = stock.cashflow

            if income_stmt.empty or balance_sheet.empty or cashflow.empty:
                raise ValueError("Financial statements not available.")

            income = income_stmt.iloc[:, 0] / 1e6
            balance = balance_sheet.iloc[:, 0] / 1e6
            cash_flow = cashflow.iloc[:, 0] / 1e6

            income_prev = income_stmt.iloc[:, 1] / 1e6
            balance_prev = balance_sheet.iloc[:, 1] / 1e6

            revenue_last = income.get('Total Revenue', 1000.0)
            revenue_prev = income_prev.get('Total Revenue', revenue_last / (1 + 0.05))
            ebit_last = income.get('EBIT', income.get('Operating Income', revenue_last * 0.20))
            ebit_margin = ebit_last / revenue_last if revenue_last != 0 else 0.20

            depreciation_last = cash_flow.get('Depreciation And Amortization',
                                              cash_flow.get('Depreciation', revenue_last * 0.05))

            capex_last = -cash_flow.get('Capital Expenditure', revenue_last * 0.06)  # positive

            current_assets = balance.get('Current Assets', 0)
            current_liab = balance.get('Current Liabilities', 0)
            current_assets_prev = balance_prev.get('Current Assets', 0)
            current_liab_prev = balance_prev.get('Current Liabilities', 0)
            delta_nwc_last = (current_assets - current_liab) - (current_assets_prev - current_liab_prev)

            pretax_income = income.get('Pretax Income', ebit_last)
            tax_provision = income.get('Tax Provision', 0)
            tax_rate = tax_provision / pretax_income if pretax_income != 0 else 0.25

            total_debt_last = balance.get('Total Debt',
                                          balance.get('Long Term Debt', 0) + balance.get('Current Debt', 0))
            cash = balance.get('Cash And Cash Equivalents', 0)
            net_debt = total_debt_last - cash

            total_debt_prev = balance_prev.get('Total Debt',
                                               balance_prev.get('Long Term Debt', 0) + balance_prev.get('Current Debt',
                                                                                                        0))
            delta_debt_last = total_debt_last - total_debt_prev

            interest_last = income.get('Interest Expense', 0)
            if interest_last < 0:
                interest_last = -interest_last

            revenue_hist = income_stmt.loc['Total Revenue'] / 1e6
            growth_rates = revenue_hist.pct_change().dropna()
            revenue_growth_rate = growth_rates.mean() if not growth_rates.empty else 0.05

            depreciation_rate = depreciation_last / revenue_last if revenue_last != 0 else 0.05
            capex_rate = capex_last / revenue_last if revenue_last != 0 else 0.06
            revenue_change = revenue_last - revenue_prev
            nwc_rate = delta_nwc_last / revenue_change if revenue_change != 0 else 0.02

            cost_debt = interest_last / total_debt_last if total_debt_last > 0 else 0.05
        except Exception as e:
            st.error(f"yfinance fetch failed: {e}. Using defaults.")
            revenue_last = 1000.0
            ebit_margin = 0.20
            tax_rate = 0.25
            depreciation_last = 50.0
            capex_last = 60.0
            delta_nwc_last = 20.0
            revenue_growth_rate = 0.05
            depreciation_rate = 0.05
            capex_rate = 0.06
            nwc_rate = 0.02
            wacc = 0.08
            net_debt = 200.0
            shares_outstanding = 100.0
            current_dividend = 2.0
            high_growth_rate = 0.10
            cost_of_equity = 0.09
            interest_last = 10.0
            delta_debt_last = 0.0
            total_debt_last = 200.0
            cost_debt = 0.05
            beta = 1.0
            market_cap = 1000.0

    # Fetch non-financial from yfinance always
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        shares_outstanding = info.get('sharesOutstanding', 100 * 1e6) / 1e6
        current_dividend = info.get('trailingAnnualDividendRate', 2.0)
        beta = info.get('beta', 1.0)
        market_cap = info.get('marketCap', revenue_last * 10) / 1e6  # approx if missing
        div_hist = stock.dividends.tail(20)
        if len(div_hist) > 1:
            div_growth_rates = div_hist.pct_change().dropna()
            high_growth_rate = div_growth_rates.mean() if not div_growth_rates.empty else 0.10
        else:
            high_growth_rate = 0.10
    except:
        shares_outstanding = 100.0
        current_dividend = 2.0
        beta = 1.0
        high_growth_rate = 0.10
        market_cap = revenue_last * 10 / 1e6

    cost_of_equity = risk_free_rate + beta * equity_premium
    debt_weight = total_debt_last / (market_cap + net_debt) if market_cap + net_debt != 0 else 0
    equity_weight = 1 - debt_weight
    wacc = (debt_weight * cost_debt * (1 - tax_rate)) + (equity_weight * cost_of_equity)

    data = {
        'revenue_last': revenue_last,
        'ebit_margin': ebit_margin,
        'tax_rate': tax_rate,
        'depreciation_last': depreciation_last,
        'capex_last': capex_last,
        'delta_nwc_last': delta_nwc_last,
        'revenue_growth_rate': revenue_growth_rate,
        'depreciation_rate': depreciation_rate,
        'capex_rate': capex_rate,
        'nwc_rate': nwc_rate,
        'wacc': wacc,
        'net_debt': net_debt,
        'shares_outstanding': shares_outstanding,
        'current_dividend': current_dividend,
        'high_growth_rate': high_growth_rate,
        'cost_of_equity': cost_of_equity,
        'interest_last': interest_last,
        'delta_debt_last': delta_debt_last,
        'total_debt_last': total_debt_last,
        'cost_debt': cost_debt
    }

    return data


# =====================================
# Streamlit Web App Logic
# =====================================

st.title("Stock Valuation Tool (DCF & DDM)")

# Sidebar for inputs
st.sidebar.header("Input Parameters")
ticker = st.sidebar.text_input("Enter stock ticker symbol (e.g., AAPL)", value="AAPL").upper()

# Fetch data button
if st.sidebar.button("Fetch Data"):
    with st.spinner("Fetching data..."):
        data = fetch_stock_data(ticker)
        st.session_state['data'] = data

# If data is fetched, display and allow overrides
if 'data' in st.session_state:
    data = st.session_state['data']

    st.sidebar.subheader("Override Assumptions (in %)")
    revenue_growth_rate = st.sidebar.number_input(
        "Growth rate for FCFF/FCFE projections",
        value=data['revenue_growth_rate'] * 100,
        step=0.1
    ) / 100

    perpetual_growth = st.sidebar.number_input(
        "Perpetual growth rate for DCF and DDM terminal values",
        value=perpetual_growth * 100,
        step=0.1
    ) / 100

    high_growth_rate = st.sidebar.number_input(
        "High growth rate for DDM",
        value=data['high_growth_rate'] * 100,
        step=0.1
    ) / 100

    stable_growth_rate = st.sidebar.number_input(
        "Stable growth rate for DDM",
        value=stable_growth_rate * 100,
        step=0.1
    ) / 100

    wacc = st.sidebar.number_input(
        "Discount rate (WACC) for FCFF-based DCF",
        value=data['wacc'] * 100,
        step=0.1
    ) / 100

    cost_of_equity = st.sidebar.number_input(
        "Discount rate (cost of equity) for FCFE-based DCF and DDM",
        value=data['cost_of_equity'] * 100,
        step=0.1
    ) / 100

    # Extract fetched values
    revenue_last = data['revenue_last']
    ebit_margin = data['ebit_margin']
    tax_rate = data['tax_rate']
    depreciation_last = data['depreciation_last']
    capex_last = data['capex_last']
    delta_nwc_last = data['delta_nwc_last']
    depreciation_rate = data['depreciation_rate']
    capex_rate = data['capex_rate']
    nwc_rate = data['nwc_rate']
    net_debt = data['net_debt']
    shares_outstanding = data['shares_outstanding']
    current_dividend = data['current_dividend']
    interest_last = data['interest_last']
    delta_debt_last = data['delta_debt_last']
    total_debt_last = data['total_debt_last']
    cost_debt = data['cost_debt']

    # Run calculations button
    if st.sidebar.button("Run Valuation"):
        with st.spinner("Running valuation..."):
            # Run FCF model (FCFF and FCFE)
            fcf_df = calculate_and_project_fcf(
                revenue_last, ebit_margin, tax_rate, depreciation_last, capex_last, delta_nwc_last,
                revenue_growth_rate, depreciation_rate, capex_rate, nwc_rate, projection_years,
                interest_last, delta_debt_last, total_debt_last, cost_debt, debt_growth_rate
            )

            # Display FCF projections
            st.header("FCF Calculation and Projection (all figures in millions USD)")
            st.dataframe(fcf_df.style.format("{:.2f}", subset=fcf_df.columns[1:]))

            # Run DCF model (using FCFF and FCFE)
            fcff_price, fcfe_price, dcf_fcff_df, dcf_fcfe_df = dcf_valuation(
                fcf_df, wacc, cost_of_equity, perpetual_growth,
                net_debt, shares_outstanding, projection_years
            )

            # Display DCF results
            st.header("DCF Valuation using FCFF (all figures except intrinsic price in millions USD)")
            st.dataframe(dcf_fcff_df.style.format("{:.2f}", subset=['FCFF', 'Discount Factor', 'PV FCFF']))
            st.write(f"Intrinsic Price per Share (FCFF): ${fcff_price:.2f} (in USD per share)")

            st.header("DCF Valuation using FCFE (all figures except intrinsic price in millions USD)")
            st.dataframe(dcf_fcfe_df.style.format("{:.2f}", subset=['FCFE', 'Discount Factor', 'PV FCFE']))
            st.write(f"Intrinsic Price per Share (FCFE): ${fcfe_price:.2f} (in USD per share)")

            # Run DDM model
            ddm_price, ddm_df = ddm_valuation(
                current_dividend, high_growth_rate, stable_growth_rate, cost_of_equity,
                high_growth_years, perpetual_growth
            )

            # Display DDM results
            st.header("DDM Valuation (all figures in USD per share)")
            st.dataframe(ddm_df.style.format("{:.2f}", subset=['Dividend', 'Discount Factor', 'PV Dividend']))
            st.write(f"Intrinsic Price per Share (DDM): ${ddm_price:.2f} (in USD per share)")

            # Plot projections
            st.header("Visual Projections")
            fig = plot_projections(fcf_df, dcf_fcff_df, dcf_fcfe_df, ddm_df)
            st.pyplot(fig)

else:
    st.info("Enter a ticker and click 'Fetch Data' to begin.")
# streamlit run "Model Adjusted V2.py" in terminal to initiate
