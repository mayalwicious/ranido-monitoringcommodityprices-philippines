
# System Testing and Validation

## Test 1: Dashboard Loading
Expected Result: The dashboard opens successfully.
Actual Result: Dashboard opened successfully.
Status: PASSED

## Test 2: Commodity Selection
Expected Result: Users can select different commodities.
Actual Result: Commodity selection works.
Status: PASSED

## Test 3: Historical Price Visualization
Expected Result: The selected commodity's historical prices appear in a line chart.
Actual Result: Historical price chart is displayed.
Status: PASSED

## Test 4: Dashboard KPI Calculation
Expected Result: Available records, latest price, price change, and variability are displayed.
Actual Result: Bangus displays 82 records, latest price of 171.89, price change of 26.73%, and CV of 10.20%.
Status: PASSED

## Test 5: Monitoring Priority Assessment
Expected Result: Each selected commodity displays its corresponding priority score and rank.
Actual Result: Priority assessments are displayed.
Status: PASSED

## Test 6: Priority Ranking Visualization
Expected Result: All nine commodities appear in the priority ranking chart and table.
Actual Result: All nine commodities are displayed.
Status: PASSED

## Test 7: Date Range Filtering
Expected Result: Users can change the analysis period, and the dashboard updates the KPIs and historical price chart accordingly.
Actual Result: Changing the selected date range updates the displayed results correctly. The expected Tomato values for January 2020 to October 2026 were verified.
Status: PASSED

## Test 8: Missing Data Handling
Expected Result: The system should handle unavailable monthly observations without inventing or incorrectly displaying prices.
Actual Result: Bangus displays 82 available records, with October 2026 as its latest available observation. November 2026 is not included as a price record.
Status: PASSED

## Test 9: Monitoring Priority Score Verification
Expected Result: The dashboard displays the correct priority score and rank for the selected commodity.
Actual Result: Bangus (Milkfish) displays a monitoring priority score of 17.15/100 and a priority rank of 8 out of 9, matching the calculated priority results.
Status: PASSED

## Test 10: Highest Priority Commodity Verification
Expected Result: Tomato should display the highest monitoring priority score and rank among the nine commodities.
Actual Result: Tomato displays a monitoring priority score of 77.96/100 and a priority rank of 1 out of 9, matching the calculated priority results.
Status: PASSED

## Test 11: Decision Support Recommendations
Expected Result: The system generates monitoring suggestions based on the selected commodity's scoring components.
Actual Result: Tomato displays monitoring suggestions based on its long-term price increase and historical variability.
Status: PASSED

## Test 12: Download Reports
Expected Result: Users can download filtered price records and commodity monitoring priority rankings as CSV files.
Actual Result: Both download buttons successfully generated and downloaded their respective CSV files.
Status: PASSED
