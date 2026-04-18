                with st.spinner("Calculating WoE and IV..."):
                    # Separate numerical and categorical features
                    numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
                    cat_features = df.select_dtypes(include=['object']).columns.tolist()
                   
                    if target_col in numeric_features:
                        numeric_features.remove(target_col)
                   
                    iv_results = []
                    woe_results = {}
                    feature_bins = {}
                    woe_mappings = {}
                   
                    # Process numerical features
                    for feature in numeric_features:
                        try:
                            bins, woe_df, iv = monotonic_woe_binning(df, feature, target_col, n_bins)
                           
                            # Check monotonicity
                            if enforce_monotonic and len(woe_df) > 1:
                                woe_values = woe_df['WoE'].values
                                is_monotonic = all(woe_values[i] <= woe_values[i+1] for i in range(len(woe_values)-1)) or \
                                              all(woe_values[i] >= woe_values[i+1] for i in range(len(woe_values)-1))
                                woe_df['Monotonic'] = is_monotonic
                            else:
                                woe_df['Monotonic'] = True
                           
                            iv_results.append({
                                'Feature': feature,
                                'IV': iv,
                                'Interpretation': interpret_iv(iv),
                                'Type': 'Numerical'
                            })
                           
                            woe_results[feature] = woe_df
                            feature_bins[feature] = bins
                           
                            # Create WoE mapping for encoding
                            woe_map = {}
                            for idx, row in woe_df.iterrows():
                                woe_map[str(row['Bin'])] = row['WoE']
                            woe_mappings[feature] = woe_map
                           
                        except Exception as e:
                            st.warning(f"Could not process {feature}: {str(e)}")
                   
                    # Process categorical features
                    for feature in cat_features:
                        try:
                            woe_df, iv = calculate_woe_iv(df, feature, target_col)
                            iv_results.append({
                                'Feature': feature,
                                'IV': iv,
                                'Interpretation': interpret_iv(iv),
                                'Type': 'Categorical'
                            })
                            woe_results[feature] = woe_df
                        except Exception as e:
                            st.warning(f"Could not process {feature}: {str(e)}")
                   
                    iv_summary = pd.DataFrame(iv_results).sort_values('IV', ascending=False)
                    st.session_state.iv_summary = iv_summary
                    st.session_state.binning_result = woe_results
                    st.session_state.feature_bins = feature_bins
                    st.session_state.woe_mappings = woe_mappings
                   
                    st.success("✅ WoE/IV Analysis Complete!")
           
            # Display Results
            if st.session_state.iv_summary is not None:
                iv_summary = st.session_state.iv_summary
               
                # IV Summary Table
                st.markdown('<p class="sub-header">Information Value Summary</p>', unsafe_allow_html=True)
               
                # Color code IV interpretation
                def color_iv(val):
                    if val < 0.02:
                        return 'background-color: #ffcccc'
                    elif val < 0.1:
                        return 'background-color: #ffffcc'
                    elif val < 0.3:
                        return 'background-color: #ccffcc'
                    else:
                        return 'background-color: #cce5ff'
               
                # CORRECTED: Changed applymap to map
                styled_iv = iv_summary.style.map(color_iv, subset=['IV'])
                st.dataframe(styled_iv, use_container_width=True)
               
                # IV Interpretation Guide
                st.markdown("""
                <div style="font-size: 0.85rem; padding: 1rem; background: #f5f5f5; border-radius: 5px;">
                <b>IV Interpretation Guide:</b><br>
                • IV < 0.02: Not useful for prediction<br>
                • 0.02 ≤ IV < 0.1: Weak predictive power<br>
                • 0.1 ≤ IV < 0.3: Medium predictive power<br>
                • 0.3 ≤ IV < 0.5: Strong predictive power<br>
                • IV ≥ 0.5: Suspicious (possible data leakage)
                </div>
                """, unsafe_allow_html=True)
               
                # IV Visualization
                st.markdown('<p class="sub-header">Feature Importance by IV</p>', unsafe_allow_html=True)
               
                fig = px.bar(
                    iv_summary.sort_values('IV', ascending=True),
                    x='IV',
                    y='Feature',
                    color='IV',
                    color_continuous_scale='RdYlGn',
                    orientation='h',
                    title='Information Value by Feature'
                )
                fig.add_vline(x=0.02, line_dash="dash", line_color="red", annotation_text="IV=0.02 (Weak)")
                fig.add_vline(x=0.1, line_dash="dash", line_color="orange", annotation_text="IV=0.1 (Medium)")
                st.plotly_chart(fig, use_container_width=True)
               
                # Feature Selection
                st.markdown('<p class="sub-header">Feature Selection</p>', unsafe_allow_html=True)
               
                col1, col2 = st.columns(2)
                with col1:
                    iv_threshold = st.slider("IV Threshold for Feature Selection",
                                            min_value=0.01, max_value=0.5, value=0.02, step=0.01)
               
                selected_features = iv_summary[iv_summary['IV'] >= iv_threshold]['Feature'].tolist()
                removed_features = iv_summary[iv_summary['IV'] < iv_threshold]['Feature'].tolist()
               
                with col2:
                    st.metric("Features Selected", len(selected_features))
                    st.metric("Features Removed", len(removed_features))
               
                if removed_features:
                    st.warning(f"⚠️ Features below IV threshold: {', '.join(removed_features)}")
               
                if st.button("✅ Confirm Feature Selection"):
                    st.session_state.selected_features = selected_features
                    st.success(f"✅ {len(selected_features)} features selected for modeling!")
               
                # Detailed WoE Analysis
                st.markdown('<p class="sub-header">Detailed WoE Analysis</p>', unsafe_allow_html=True)
               
                if st.session_state.binning_result:
                    selected_feature = st.selectbox(
                        "Select Feature for Detailed Analysis",
                        list(st.session_state.binning_result.keys())
                    )
                   
                    if selected_feature:
                        woe_df = st.session_state.binning_result[selected_feature]
                       
                        col1, col2 = st.columns(2)
                       
                        with col1:
                            # WoE Trend Plot
                            fig = go.Figure()
                            fig.add_trace(go.Bar(
                                x=woe_df['Bin'] if 'Bin' in woe_df.columns else woe_df['Value'].astype(str),
                                y=woe_df['WoE'],
                                name='WoE',
                                marker_color=woe_df['WoE'].apply(lambda x: '#28a745' if x > 0 else '#dc3545')
                            ))
                            fig.update_layout(
                                title=f'WoE by Bin - {selected_feature}',
                                xaxis_title='Bin',
                                yaxis_title='Weight of Evidence',
                                height=400
                            )
                            st.plotly_chart(fig, use_container_width=True)
                       
                        with col2:
                            # Default Rate Plot
                            if 'Default_Rate' in woe_df.columns:
                                fig = go.Figure()
                                fig.add_trace(go.Bar(
                                    x=woe_df['Bin'],
                                    y=woe_df['Default_Rate'] * 100,
                                    name='Default Rate %',
                                    marker_color='#ff7f0e'
                                ))
                                fig.update_layout(
                                    title=f'Default Rate by Bin - {selected_feature}',
                                    xaxis_title='Bin',
                                    yaxis_title='Default Rate (%)',
                                    height=400
                                )
                                st.plotly_chart(fig, use_container_width=True)
                       
                        # WoE Table
                        st.markdown("**WoE Details:**")
                        st.dataframe(woe_df.round(4), use_container_width=True)

# ============================================
# PAGE 4: CREDIT RISK MODELING
# ============================================
elif page == "🤖 Credit Risk Modeling":
    st.markdown('<p class="main-header">🤖 Credit Risk Modeling</p>', unsafe_allow_html=True)
   
    if st.session_state.cleaned_df is None or st.session_state.iv_summary is None:
        st.warning("⚠️ Please complete WoE/IV analysis first.")
    else:
        df = st.session_state.cleaned_df.copy()
        target_col = st.session_state.target_col
        iv_summary = st.session_state.iv_summary
       
        st.markdown("""
        <div class="alert-info">
            <b>Probability of Default (PD) Modeling</b><br>
            Training a Logistic Regression model to predict credit default probability.
        </div>
        """, unsafe_allow_html=True)
       
        # Feature Selection for Modeling
        st.markdown('<p class="sub-header">Feature Selection</p>', unsafe_allow_html=True)
       
        # Get features with sufficient IV
        good_iv_features = iv_summary[iv_summary['IV'] >= 0.02]['Feature'].tolist()
       
        # Filter to only numeric features that exist in df
        available_features = [f for f in good_iv_features if f in df.columns and df[f].dtype in [np.number, 'float64', 'int64']]
       
        selected_features = st.multiselect(
            "Select Features for Model",
            available_features,
            default=available_features[:min(10, len(available_features))]
        )
       
        if selected_features:
            # VIF Analysis
            st.markdown('<p class="sub-header">Multicollinearity Check (VIF)</p>', unsafe_allow_html=True)
           
            if st.button("Calculate VIF"):
                with st.spinner("Calculating VIF..."):
                    X_vif = df[selected_features].dropna()
                    vif_results = calculate_vif(X_vif)
                    st.session_state.vif_results = vif_results
                   
                    # Color code VIF
                    def color_vif(val):
                        if val < 5:
                            return 'background-color: #ccffcc'
                        elif val < 10:
                            return 'background-color: #ffffcc'
                        else:
                            return 'background-color: #ffcccc'
                   
                    # CORRECTED: Changed applymap to map
                    styled_vif = vif_results.style.map(color_vif, subset=['VIF'])
                    st.dataframe(styled_vif, use_container_width=True)
                   
                    # Remove high VIF features
                    high_vif_features = vif_results[vif_results['VIF'] > 10]['Feature'].tolist()
                    if high_vif_features:
                        st.warning(f"⚠️ High VIF features (>10) should be considered for removal: {', '.join(high_vif_features)}")
           
            # Model Training Configuration
            st.markdown('<p class="sub-header">Model Training Configuration</p>', unsafe_allow_html=True)
           
            col1, col2, col3 = st.columns(3)
            with col1:
                test_size = st.slider("Test Set Size (%)", 10, 40, 20)
            with col2:
                random_state = st.number_input("Random State", 0, 1000, 42)
            with col3:
                class_weight = st.selectbox("Class Weight", ['balanced', None])
           
            if st.button("🚀 Train Model", type="primary"):
                with st.spinner("Training model..."):
                    # Prepare data
                    X = df[selected_features].copy()
                    y = df[target_col].copy()
                   
                    # Handle missing values
                    X = X.fillna(X.median())
                   
                    # Train-test split
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size/100, random_state=random_state, stratify=y
                    )
                   
                    # Scale features
                    scaler = StandardScaler()
                    X_train_scaled = scaler.fit_transform(X_train)
                    X_test_scaled = scaler.transform(X_test)
                   
                    # Train model
                    model = LogisticRegression(
                        class_weight=class_weight,
                        max_iter=1000,
                        random_state=random_state
                    )
                    model.fit(X_train_scaled, y_train)
                   
                    # Store in session state
                    st.session_state.model = model
                    st.session_state.scaler = scaler
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_train = y_train
                    st.session_state.y_test = y_test
                    st.session_state.processed_features = selected_features
                   
                    st.success("✅ Model trained successfully!")
       
        # Model Evaluation
        if st.session_state.model is not None:
            model = st.session_state.model
            X_test = st.session_state.X_test
            y_test = st.session_state.y_test
            X_train = st.session_state.X_train
            y_train = st.session_state.y_train
            scaler = st.session_state.scaler
           
            st.markdown('<p class="sub-header">Model Performance</p>', unsafe_allow_html=True)
           
            # Get predictions
            X_train_scaled = scaler.transform(X_train)
            X_test_scaled = scaler.transform(X_test)
           
            y_pred_proba_train = model.predict_proba(X_train_scaled)[:, 1]
            y_pred_proba_test = model.predict_proba(X_test_scaled)[:, 1]
            y_pred_test = model.predict(X_test_scaled)
           
            # Metrics
            train_auc = roc_auc_score(y_train, y_pred_proba_train)
            test_auc = roc_auc_score(y_test, y_pred_proba_test)
           
            # KS Statistic
            def calculate_ks(y_true, y_pred_proba):
                fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
                return max(tpr - fpr)
           
            ks_train = calculate_ks(y_train, y_pred_proba_train)
            ks_test = calculate_ks(y_test, y_pred_proba_test)
           
            # Gini Coefficient
            gini_train = 2 * train_auc - 1
            gini_test = 2 * test_auc - 1
           
            # Display metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Train AUC", f"{train_auc:.4f}")
            with col2:
                st.metric("Test AUC", f"{test_auc:.4f}")
            with col3:
                st.metric("Train Gini", f"{gini_train:.4f}")
            with col4:
                st.metric("Test Gini", f"{gini_test:.4f}")
           
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Train KS", f"{ks_train:.4f}")
            with col2:
                st.metric("Test KS", f"{ks_test:.4f}")
           
            # Store metrics
            st.session_state.model_metrics = {
                'train_auc': train_auc,
                'test_auc': test_auc,
                'train_ks': ks_train,
                'test_ks': ks_test,
                'train_gini': gini_train,
                'test_gini': gini_test
            }
           
            # ROC Curve
            st.markdown('<p class="sub-header">ROC Curve</p>', unsafe_allow_html=True)
           
            fig = go.Figure()
           
            # Train ROC
            fpr_train, tpr_train, _ = roc_curve(y_train, y_pred_proba_train)
            fig.add_trace(go.Scatter(
                x=fpr_train, y=tpr_train,
                name=f'Train (AUC = {train_auc:.3f})',
                line=dict(color='#1f77b4', width=2)
            ))
           
            # Test ROC
            fpr_test, tpr_test, _ = roc_curve(y_test, y_pred_proba_test)
            fig.add_trace(go.Scatter(
                x=fpr_test, y=tpr_test,
                name=f'Test (AUC = {test_auc:.3f})',
                line=dict(color='#ff7f0e', width=2)
            ))
           
            # Diagonal line
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                name='Random',
                line=dict(color='gray', dash='dash')
            ))
           
            fig.update_layout(
                title='ROC Curve - Train vs Test',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=500,
                showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)
           
            # Confusion Matrix
            st.markdown('<p class="sub-header">Confusion Matrix (Test Set)</p>', unsafe_allow_html=True)
           
            cm = confusion_matrix(y_test, y_pred_test)
           
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predicted Good', 'Predicted Bad'],
                y=['Actual Good', 'Actual Bad'],
                text=cm,
                texttemplate="%{text}",
                colorscale='Blues',
                showscale=False
            ))
            fig.update_layout(
                title='Confusion Matrix',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
           
            # Classification Report
            st.markdown('<p class="sub-header">Classification Report</p>', unsafe_allow_html=True)
            report = classification_report(y_test, y_pred_test, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.round(4), use_container_width=True)
           
            # Feature Coefficients
            st.markdown('<p class="sub-header">Model Coefficients</p>', unsafe_allow_html=True)
           
            coef_df = pd.DataFrame({
                'Feature': st.session_state.processed_features,
                'Coefficient': model.coef_[0],
                'Abs_Coefficient': np.abs(model.coef_[0])
            }).sort_values('Abs_Coefficient', ascending=False)
           
            fig = px.bar(
                coef_df,
                x='Coefficient',
                y='Feature',
                orientation='h',
                color='Coefficient',
                color_continuous_scale='RdYlGn',
                title='Logistic Regression Coefficients'
            )
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 5: CREDIT SCORECARD
# ============================================
elif page == "💳 Credit Scorecard":
    st.markdown('<p class="main-header">💳 Credit Scorecard</p>', unsafe_allow_html=True)
   
    if st.session_state.model is None:
        st.warning("⚠️ Please train the credit risk model first.")
    else:
        st.markdown("""
        <div class="alert-info">
            <b>Credit Scorecard Development</b><br>
            Converting Probability of Default (PD) to credit scores using the standard scorecard formula.
        </div>
        """, unsafe_allow_html=True)
       
        # Scorecard Parameters
        st.markdown('<p class="sub-header">Scorecard Parameters</p>', unsafe_allow_html=True)
       
        col1, col2, col3 = st.columns(3)
        with col1:
            base_score = st.number_input("Base Score", min_value=100, max_value=1000, value=600)
        with col2:
            base_odds = st.number_input("Base Odds (Good:Bad)", min_value=1, max_value=100, value=20)
        with col3:
            pdo = st.number_input("Points to Double Odds (PDO)", min_value=10, max_value=100, value=20)
       
        # Scorecard Formula
        st.markdown('<p class="sub-header">Scorecard Formula</p>', unsafe_allow_html=True)
       
        factor = pdo / np.log(2)
        offset = base_score - factor * np.log(base_odds)
       
        st.markdown(f"""
        <div style="background: #f5f5f5; padding: 1rem; border-radius: 5px; font-family: monospace;">
        <b>Score = Offset + Factor × ln(Odds)</b><br><br>
        • Factor = PDO / ln(2) = {factor:.4f}<br>
        • Offset = Base Score - Factor × ln(Base Odds) = {offset:.4f}<br>
        • Score = {offset:.4f} + {factor:.4f} × ln(Odds)
        </div>
        """, unsafe_allow_html=True)
       
        if st.button("📊 Calculate Scores", type="primary"):
            with st.spinner("Calculating credit scores..."):
                model = st.session_state.model
                scaler = st.session_state.scaler
                X_train = st.session_state.X_train
                X_test = st.session_state.X_test
                y_train = st.session_state.y_train
                y_test = st.session_state.y_test
               
                # Calculate PD and scores
                X_train_scaled = scaler.transform(X_train)
                X_test_scaled = scaler.transform(X_test)
               
                train_pd = model.predict_proba(X_train_scaled)[:, 1]
                test_pd = model.predict_proba(X_test_scaled)[:, 1]
               
                # Calculate odds and scores
                train_odds = (1 - train_pd) / train_pd
                test_odds = (1 - test_pd) / test_pd
               
                train_scores = offset + factor * np.log(train_odds)
                test_scores = offset + factor * np.log(test_odds)
               
                st.session_state.train_scores = train_scores
                st.session_state.test_scores = test_scores
                st.session_state.scorecard_params = {
                    'base_score': base_score,
                    'base_odds': base_odds,
                    'pdo': pdo,
                    'factor': factor,
                    'offset': offset
                }
               
                st.success("✅ Scores calculated successfully!")
       
        # Display Scorecard Results
        if st.session_state.train_scores is not None:
            train_scores = st.session_state.train_scores
            test_scores = st.session_state.test_scores
           
            # Score Statistics
            st.markdown('<p class="sub-header">Score Statistics</p>', unsafe_allow_html=True)
           
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Train Min Score", f"{train_scores.min():.0f}")
            with col2:
                st.metric("Train Max Score", f"{train_scores.max():.0f}")
            with col3:
                st.metric("Train Mean Score", f"{train_scores.mean():.0f}")
            with col4:
                st.metric("Train Std Score", f"{train_scores.std():.0f}")
           
            # Score Distribution
            st.markdown('<p class="sub-header">Score Distribution</p>', unsafe_allow_html=True)
           
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=train_scores,
                name='Train Scores',
                marker_color='#1f77b4',
                opacity=0.7
            ))
            fig.add_trace(go.Histogram(
                x=test_scores,
                name='Test Scores',
                marker_color='#ff7f0e',
                opacity=0.7
            ))
           
            fig.update_layout(
                title='Credit Score Distribution',
                xaxis_title='Credit Score',
                yaxis_title='Frequency',
                barmode='overlay',
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
           
            # Risk Segmentation
            st.markdown('<p class="sub-header">Risk Segmentation</p>', unsafe_allow_html=True)
           
            col1, col2, col3 = st.columns(3)
            with col1:
                low_threshold = st.number_input("Low Risk Threshold", min_value=500, max_value=800, value=700)
            with col2:
                high_threshold = st.number_input("High Risk Threshold", min_value=400, max_value=700, value=550)
            with col3:
                st.write("")  # Spacer
           
            # Risk Segmentation Function
            def segment_risk(score):
                if score >= low_threshold:
                    return 'Low Risk'
                elif score >= high_threshold:
                    return 'Medium Risk'
                else:
                    return 'High Risk'
           
            train_segments = pd.Series(train_scores).apply(segment_risk)
            test_segments = pd.Series(test_scores).apply(segment_risk)
           
            # Segmentation Summary
            col1, col2 = st.columns(2)
           
            with col1:
                st.markdown("**Train Set Segmentation**")
                train_seg_counts = train_segments.value_counts()
                fig = px.pie(
                    values=train_seg_counts.values,
                    names=train_seg_counts.index,
                    title='Train Set Risk Segmentation',
                    color=train_seg_counts.index,
                    color_discrete_map={'Low Risk': '#28a745', 'Medium Risk': '#ffc107', 'High Risk': '#dc3545'}
                )
                st.plotly_chart(fig, use_container_width=True)
           
            with col2:
                st.markdown("**Test Set Segmentation**")
                test_seg_counts = test_segments.value_counts()
                fig = px.pie(
                    values=test_seg_counts.values,
                    names=test_seg_counts.index,
                    title='Test Set Risk Segmentation',
                    color=test_seg_counts.index,
                    color_discrete_map={'Low Risk': '#28a745', 'Medium Risk': '#ffc107', 'High Risk': '#dc3545'}
                )
                st.plotly_chart(fig, use_container_width=True)
           
            # Decision Logic
            st.markdown('<p class="sub-header">Decision Logic</p>', unsafe_allow_html=True)
           
            st.markdown("""
            <div style="display: flex; gap: 1rem;">
                <div style="flex: 1; background: #d4edda; padding: 1rem; border-radius: 5px; text-align: center;">
                    <h4 style="color: #155724; margin: 0;">✅ APPROVE</h4>
                    <p style="color: #155724; margin: 0;">Score ≥ {}</p>
                </div>
                <div style="flex: 1; background: #fff3cd; padding: 1rem; border-radius: 5px; text-align: center;">
                    <h4 style="color: #856404; margin: 0;">⚠️ MANUAL REVIEW</h4>
                    <p style="color: #856404; margin: 0;">Score: {} - {}</p>
                </div>
                <div style="flex: 1; background: #f8d7da; padding: 1rem; border-radius: 5px; text-align: center;">
                    <h4 style="color: #721c24; margin: 0;">❌ REJECT</h4>
                    <p style="color: #721c24; margin: 0;">Score < {}</p>
                </div>
            </div>
            """.format(low_threshold, high_threshold, low_threshold, high_threshold), unsafe_allow_html=True)
           
            # Decision Summary Table
            decision_summary = pd.DataFrame({
                'Risk Segment': ['Low Risk', 'Medium Risk', 'High Risk'],
                'Score Range': [f'≥ {low_threshold}', f'{high_threshold} - {low_threshold}', f'< {high_threshold}'],
                'Decision': ['Approve', 'Manual Review', 'Reject'],
                'Train Count': [train_seg_counts.get('Low Risk', 0),
                               train_seg_counts.get('Medium Risk', 0),
                               train_seg_counts.get('High Risk', 0)],
                'Train %': [f"{train_seg_counts.get('Low Risk', 0)/len(train_segments)*100:.1f}%",
                           f"{train_seg_counts.get('Medium Risk', 0)/len(train_segments)*100:.1f}%",
                           f"{train_seg_counts.get('High Risk', 0)/len(train_segments)*100:.1f}%"]
            })
            st.dataframe(decision_summary, use_container_width=True)
           
            # Score vs Default Rate Analysis
            st.markdown('<p class="sub-header">Score vs Default Rate Analysis</p>', unsafe_allow_html=True)
           
            # Create score bins
            score_bins = pd.cut(test_scores, bins=10)
            score_analysis = pd.DataFrame({
                'Score Range': score_bins,
                'Default': st.session_state.y_test.values
            }).groupby('Score Range')['Default'].agg(['mean', 'count']).reset_index()
            score_analysis.columns = ['Score Range', 'Default Rate', 'Count']
           
            fig = make_subplots(specs=[[{"secondary_y": True}]])
           
            fig.add_trace(
                go.Bar(x=score_analysis['Score Range'].astype(str),
                       y=score_analysis['Count'],
                       name='Count',
                       marker_color='#1f77b4'),
                secondary_y=False
            )
           
            fig.add_trace(
                go.Scatter(x=score_analysis['Score Range'].astype(str),
                          y=score_analysis['Default Rate'] * 100,
                          name='Default Rate (%)',
                          marker_color='#dc3545',
                          mode='lines+markers'),
                secondary_y=True
            )
           
            fig.update_layout(
                title='Score Distribution vs Default Rate',
                height=500
            )
            fig.update_yaxes(title_text="Count", secondary_y=False)
            fig.update_yaxes(title_text="Default Rate (%)", secondary_y=True)
           
            st.plotly_chart(fig, use_container_width=True)

# ============================================
# PAGE 6: UPLOAD MONITORING DATASET
# ============================================
elif page == "📤 Upload Monitoring Dataset":
    st.markdown('<p class="main-header">📤 Upload Monitoring Dataset</p>', unsafe_allow_html=True)
   
    if st.session_state.model is None:
        st.warning("⚠️ Please train the credit risk model first before uploading monitoring data.")
    else:
        st.markdown("""
        <div class="alert-info">
            <b>Model Monitoring Setup</b><br>
            Upload a NEW dataset (e.g., recent month data) to monitor model performance and detect data drift.
            The dataset must have the same feature columns as the training data.
        </div>
        """, unsafe_allow_html=True)
       
        # Show expected features
        st.markdown('<p class="sub-header">Expected Features</p>', unsafe_allow_html=True)
        expected_features = st.session_state.processed_features
        st.write(f"The monitoring dataset must contain these {len(expected_features)} features:")
        st.code(", ".join(expected_features))
       
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Monitoring Dataset (CSV)",
            type=['csv'],
            help="Upload new data for model monitoring"
        )
       
        if uploaded_file is not None:
            try:
                monitoring_df = pd.read_csv(uploaded_file)
                st.success(f"✅ Monitoring dataset loaded! Shape: {monitoring_df.shape}")
               
                # Check for required features
                missing_features = set(expected_features) - set(monitoring_df.columns)
                extra_features = set(monitoring_df.columns) - set(expected_features)
               
                if st.session_state.target_col in extra_features:
                    extra_features = extra_features - {st.session_state.target_col}
               
                col1, col2 = st.columns(2)
               
                with col1:
                    if missing_features:
                        st.error(f"❌ Missing features: {', '.join(missing_features)}")
                    else:
                        st.success("✅ All required features present!")
               
                with col2:
                    if extra_features:
                        st.warning(f"⚠️ Extra columns (will be ignored): {', '.join(extra_features)}")
               
                # Data Preview
                st.markdown('<p class="sub-header">Monitoring Data Preview</p>', unsafe_allow_html=True)
                st.dataframe(monitoring_df.head(10), use_container_width=True)
               
                # Summary Statistics Comparison
                st.markdown('<p class="sub-header">Summary Statistics Comparison</p>', unsafe_allow_html=True)
               
                train_df = st.session_state.cleaned_df
                comparison_stats = []
               
                for feature in expected_features:
                    if feature in monitoring_df.columns:
                        comparison_stats.append({
                            'Feature': feature,
                            'Train Mean': train_df[feature].mean(),
                            'Monitor Mean': monitoring_df[feature].mean(),
                            'Train Std': train_df[feature].std(),
                            'Monitor Std': monitoring_df[feature].std(),
                            'Mean Diff %': abs(monitoring_df[feature].mean() - train_df[feature].mean()) / train_df[feature].mean() * 100 if train_df[feature].mean() != 0 else 0
                        })
               
                comparison_df = pd.DataFrame(comparison_stats)
                st.dataframe(comparison_df.round(4), use_container_width=True)
               
                # Confirm upload
                if st.button("✅ Confirm Monitoring Dataset", type="primary"):
                    st.session_state.monitoring_df = monitoring_df
                    st.success("✅ Monitoring dataset confirmed! Go to the Monitoring Dashboard to analyze drift.")
                   
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")

# ============================================
# PAGE 7: MODEL MONITORING DASHBOARD
# ============================================
elif page == "📉 Model Monitoring Dashboard":
    st.markdown('<p class="main-header">📉 Model Monitoring Dashboard</p>', unsafe_allow_html=True)
   
    if st.session_state.monitoring_df is None:
        st.warning("⚠️ Please upload a monitoring dataset first.")
    elif st.session_state.model is None:
        st.warning("⚠️ Please train the model first.")
    else:
        train_df = st.session_state.cleaned_df
        monitoring_df = st.session_state.monitoring_df
        model = st.session_state.model
        scaler = st.session_state.scaler
        features = st.session_state.processed_features
       
        st.markdown("""
        <div class="alert-info">
            <b>Model Monitoring & Drift Detection</b><br>
            Comparing training data with new monitoring data to detect model drift using PSI and CSI metrics.
        </div>
        """, unsafe_allow_html=True)
       
        # Calculate PSI for all features
        st.markdown('<p class="sub-header">Population Stability Index (PSI) Analysis</p>', unsafe_allow_html=True)
       
        if st.button("🔄 Run Drift Analysis", type="primary"):
            with st.spinner("Calculating PSI and CSI..."):
                psi_results = []
                csi_results = []
               
                for feature in features:
                    if feature in monitoring_df.columns:
                        # PSI calculation
                        psi_value, psi_df = calculate_psi(
                            train_df[feature].dropna().values,
                            monitoring_df[feature].dropna().values
                        )
                       
                        # CSI calculation
                        csi_value, csi_df = calculate_csi(train_df, monitoring_df, feature)
                       
                        psi_results.append({
                            'Feature': feature,
                            'PSI': psi_value,
                            'CSI': csi_value,
                            'Status': interpret_psi(psi_value)[0]
                        })
               
                psi_summary = pd.DataFrame(psi_results).sort_values('PSI', ascending=False)
                st.session_state.psi_results = psi_summary
                st.session_state.csi_results = psi_summary
               
                st.success("✅ Drift analysis complete!")
       
        # Display PSI Results
        if st.session_state.psi_results is not None:
            psi_summary = st.session_state.psi_results
           
            # Overall PSI Status
            st.markdown('<p class="sub-header">Drift Alert Summary</p>', unsafe_allow_html=True)
           
            major_drift = psi_summary[psi_summary['PSI'] > 0.25]
            moderate_drift = psi_summary[(psi_summary['PSI'] > 0.1) & (psi_summary['PSI'] <= 0.25)]
            no_drift = psi_summary[psi_summary['PSI'] <= 0.1]
           
            col1, col2, col3 = st.columns(3)
           
            with col1:
                if len(major_drift) > 0:
                    st.markdown(f"""
                    <div class="alert-danger">
                        <b>🔴 MAJOR DRIFT</b><br>
                        {len(major_drift)} feature(s) with PSI > 0.25<br>
                        <small>Action Required!</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="alert-success">
                        <b>🟢 No Major Drift</b><br>
                        All features PSI ≤ 0.25
                    </div>
                    """, unsafe_allow_html=True)
           
            with col2:
                if len(moderate_drift) > 0:
                    st.markdown(f"""
                    <div class="alert-warning">
                        <b>🟡 MODERATE DRIFT</b><br>
                        {len(moderate_drift)} feature(s) with 0.1 < PSI ≤ 0.25<br>
                        <small>Review Recommended</small>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="alert-success">
                        <b>🟢 No Moderate Drift</b><br>
                        All features PSI ≤ 0.1
                    </div>
                    """, unsafe_allow_html=True)
           
            with col3:
                st.metric("Features Stable", f"{len(no_drift)} / {len(psi_summary)}")
           
            # PSI Table
            st.markdown('<p class="sub-header">PSI Details by Feature</p>', unsafe_allow_html=True)
           
            # Color code PSI
            def color_psi(val):
                if val <= 0.1:
                    return 'background-color: #d4edda'
                elif val <= 0.25:
                    return 'background-color: #fff3cd'
                else:
                    return 'background-color: #f8d7da'
           
            # FIX: Round the DataFrame BEFORE styling
            psi_summary_rounded = psi_summary.round(4)
            # CORRECTED: Changed applymap to map
            styled_psi = psi_summary_rounded.style.map(color_psi, subset=['PSI'])
            st.dataframe(styled_psi, use_container_width=True)
           
            # PSI Interpretation Guide
            st.markdown("""
            <div style="font-size: 0.85rem; padding: 1rem; background: #f5f5f5; border-radius: 5px;">
            <b>PSI Interpretation:</b><br>
            • PSI ≤ 0.1: No significant change (Green)<br>
            • 0.1 < PSI ≤ 0.25: Moderate change - review needed (Yellow)<br>
            • PSI > 0.25: Significant change - action required (Red)
            </div>
            """, unsafe_allow_html=True)
           
            # PSI Visualization
            st.markdown('<p class="sub-header">PSI Visualization</p>', unsafe_allow_html=True)
           
            fig = px.bar(
                psi_summary,
                x='PSI',
                y='Feature',
                orientation='h',
                color='PSI',
                color_continuous_scale=['#28a745', '#ffc107', '#dc3545'],
                title='Population Stability Index by Feature'
            )
            fig.add_vline(x=0.1, line_dash="dash", line_color="orange", annotation_text="PSI=0.1")
            fig.add_vline(x=0.25, line_dash="dash", line_color="red", annotation_text="PSI=0.25")
            st.plotly_chart(fig, use_container_width=True)
           
            # Score Distribution Comparison
            st.markdown('<p class="sub-header">Score Distribution Comparison</p>', unsafe_allow_html=True)
           
            # Calculate scores for monitoring data
            X_monitor = monitoring_df[features].fillna(monitoring_df[features].median())
            X_monitor_scaled = scaler.transform(X_monitor)
            monitor_pd = model.predict_proba(X_monitor_scaled)[:, 1]
           
            params = st.session_state.scorecard_params
            monitor_odds = (1 - monitor_pd) / monitor_pd
            monitor_scores = params['offset'] + params['factor'] * np.log(monitor_odds)
           
            train_scores = st.session_state.train_scores
           
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=train_scores,
                name='Training Scores',
                marker_color='#1f77b4',
                opacity=0.6,
                histnorm='probability density'
            ))
            fig.add_trace(go.Histogram(
                x=monitor_scores,
                name='Monitoring Scores',
                marker_color='#ff7f0e',
                opacity=0.6,
                histnorm='probability density'
            ))
           
            fig.update_layout(
                title='Score Distribution: Training vs Monitoring',
                xaxis_title='Credit Score',
                yaxis_title='Density',
                barmode='overlay',
                height=500
            )
            st.plotly_chart(fig, use_container_width=True)
           
            # Score PSI
            score_psi, score_psi_df = calculate_psi(train_scores, monitor_scores)
           
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Score PSI", f"{score_psi:.4f}")
            with col2:
                status, color = interpret_psi(score_psi)
                if color == "success":
                    st.success(f"Status: {status}")
                elif color == "warning":
                    st.warning(f"Status: {status}")
                else:
                    st.error(f"Status: {status}")
           
            # Feature Distribution Comparison
            st.markdown('<p class="sub-header">Feature Distribution Comparison</p>', unsafe_allow_html=True)
           
            selected_feature = st.selectbox(
                "Select Feature to Compare",
                features
            )
           
            if selected_feature:
                col1, col2 = st.columns(2)
               
                with col1:
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(
                        x=train_df[selected_feature].dropna(),
                        name='Training',
                        marker_color='#1f77b4',
                        opacity=0.7,
                        histnorm='probability density'
                    ))
                    fig.add_trace(go.Histogram(
                        x=monitoring_df[selected_feature].dropna(),
                        name='Monitoring',
                        marker_color='#ff7f0e',
                        opacity=0.7,
                        histnorm='probability density'
                    ))
                    fig.update_layout(
                        title=f'{selected_feature} Distribution',
                        xaxis_title=selected_feature,
                        yaxis_title='Density',
                        barmode='overlay',
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
               
                with col2:
                    # Box plot comparison
                    fig = go.Figure()
                    fig.add_trace(go.Box(
                        y=train_df[selected_feature].dropna(),
                        name='Training',
                        marker_color='#1f77b4'
                    ))
                    fig.add_trace(go.Box(
                        y=monitoring_df[selected_feature].dropna(),
                        name='Monitoring',
                        marker_color='#ff7f0e'
                    ))
                    fig.update_layout(
                        title=f'{selected_feature} Box Plot Comparison',
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
           
            # Model Governance Summary
            st.markdown('<p class="sub-header">Model Governance Summary</p>', unsafe_allow_html=True)
           
            # Generate recommendations
            recommendations = []
           
            if len(major_drift) > 0:
                recommendations.append({
                    'Priority': 'HIGH',
                    'Issue': f'{len(major_drift)} feature(s) with major drift (PSI > 0.25)',
                    'Recommendation': 'Immediate model retraining recommended. Features: ' + ', '.join(major_drift['Feature'].tolist())
                })
           
            if len(moderate_drift) > 0:
                recommendations.append({
                    'Priority': 'MEDIUM',
                    'Issue': f'{len(moderate_drift)} feature(s) with moderate drift',
                    'Recommendation': 'Monitor closely. Consider model recalibration. Features: ' + ', '.join(moderate_drift['Feature'].tolist())
                })
           
            if score_psi > 0.25:
                recommendations.append({
                    'Priority': 'HIGH',
                    'Issue': f'Score PSI ({score_psi:.3f}) indicates major drift',
                    'Recommendation': 'Review scorecard and consider redevelopment'
                })
           
            if not recommendations:
                recommendations.append({
                    'Priority': 'LOW',
                    'Issue': 'No significant drift detected',
                    'Recommendation': 'Continue regular monitoring schedule'
                })
           
            rec_df = pd.DataFrame(recommendations)
           
            def color_priority(val):
                if val == 'HIGH':
                    return 'background-color: #f8d7da'
                elif val == 'MEDIUM':
                    return 'background-color: #fff3cd'
                else:
                    return 'background-color: #d4edda'
           
            # CORRECTED: Changed applymap to map
            styled_rec = rec_df.style.map(color_priority, subset=['Priority'])
            st.dataframe(styled_rec, use_container_width=True)
           
            # Download Report
            st.markdown('<p class="sub-header">Export Monitoring Report</p>', unsafe_allow_html=True)
           
            report_data = {
                'PSI Summary': psi_summary,
                'Recommendations': rec_df,
                'Score Statistics': pd.DataFrame({
                    'Dataset': ['Training', 'Monitoring'],
                    'Mean Score': [train_scores.mean(), monitor_scores.mean()],
                    'Std Score': [train_scores.std(), monitor_scores.std()],
                    'Min Score': [train_scores.min(), monitor_scores.min()],
                    'Max Score': [train_scores.max(), monitor_scores.max()]
                })
            }
           
            # Create Excel-like report
            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                for sheet_name, df_rep in report_data.items():
                    df_rep.to_excel(writer, sheet_name=sheet_name, index=False)
           
            st.download_button(
                "📥 Download Monitoring Report (Excel)",
                data=output.getvalue(),
                file_name="credit_risk_monitoring_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1rem; background: #f5f5f5; border-radius: 5px;">
    <p style="margin: 0; color: #666; font-size: 0.85rem;">
        <b>Credit Risk Platform</b> | Production Credit Risk Decision System<br>
        © 2024 | All Rights Reserved
    </p>
</div>
""", unsafe_allow_html=True)
