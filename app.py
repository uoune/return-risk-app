import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ============================================================
# 模拟历史退货数据
# ============================================================
def build_history():
    records = [
        {"退货单号": "SF1000000001", "手机号": "13800001111", "收货地址": "A市B区阳光小区1栋", "退货原因": "七天无理由", "是否欺诈标记": "是"},
        {"退货单号": "SF1000000002", "手机号": "13800001111", "收货地址": "A市B区阳光小区1栋", "退货原因": "质量问题", "是否欺诈标记": "是"},
        {"退货单号": "SF1000000003", "手机号": "13900002222", "收货地址": "A市B区阳光小区1栋", "退货原因": "尺码不符", "是否欺诈标记": "未标记"},
        {"退货单号": "SF1000000004", "手机号": "13700003333", "收货地址": "A市B区阳光小区1栋", "退货原因": "七天无理由", "是否欺诈标记": "否"},
        {"退货单号": "SF1000000005", "手机号": "13611112222", "收货地址": "A市B区阳光小区1栋", "退货原因": "其他", "是否欺诈标记": "未标记"},
        {"退货单号": "SF9999999999", "手机号": "13600004444", "收货地址": "C市D区幸福花园2栋", "退货原因": "七天无理由", "是否欺诈标记": "否"},
        {"退货单号": "SF9999999999", "手机号": "13500005555", "收货地址": "E市F区和平路10号", "退货原因": "质量问题", "是否欺诈标记": "未标记"},
        {"退货单号": "SF2000000001", "手机号": "13400006666", "收货地址": "G市H区翠湖小区3栋", "退货原因": "尺码不符", "是否欺诈标记": "否"},
        {"退货单号": "SF2000000002", "手机号": "13300007777", "收货地址": "I市J区学府路5号", "退货原因": "七天无理由", "是否欺诈标记": "未标记"},
        {"退货单号": "SF2000000003", "手机号": "13200008888", "收货地址": "K市L区滨江花园6栋", "退货原因": "质量问题", "是否欺诈标记": "否"}
    ]
    return pd.DataFrame(records)

# ============================================================
# 统一风控分段规则
# ============================================================
def get_risk_level_info(prob):
    if prob >= 0.7:
        return "高风险", "🔴 前置规则：拦截退款，人工核验实物"
    elif prob >= 0.4:
        return "中高风险", "🟡 前置规则：延迟退款至回仓核验"
    elif prob >= 0.15:
        return "低风险", "🔵 前置规则：正常退款但标记复核"
    else:
        return "无风险", "🟢 前置规则：正常退款，回仓后进入质检分级"

# ============================================================
# 特征提取 + 模型训练 + 预测
# ============================================================
def extract_features(phone, address, tracking, history_df):
    phone_fraud_count = len(history_df[(history_df["手机号"] == phone) & (history_df["是否欺诈标记"] == "是")])
    addr_phone_count = history_df[history_df["收货地址"] == address]["手机号"].nunique()
    tracking_seen = 1 if tracking in history_df["退货单号"].values else 0
    phone_total_returns = len(history_df[history_df["手机号"] == phone])
    return [phone_fraud_count, addr_phone_count, tracking_seen, phone_total_returns]

def build_training_data(history_df):
    X, y = [], []
    for _, row in history_df.iterrows():
        feats = extract_features(row["手机号"], row["收货地址"], row["退货单号"], history_df)
        label = 1 if row["是否欺诈标记"] == "是" else 0
        X.append(feats)
        y.append(label)
    return np.array(X), np.array(y)

@st.cache_resource
def train_model(history_df):
    X, y = build_training_data(history_df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(X_scaled, y)
    return model, scaler

def predict_fraud_probability(phone, address, tracking, history_df, model, scaler):
    feats = extract_features(phone, address, tracking, history_df)
    feats_scaled = scaler.transform([feats])
    prob = model.predict_proba(feats_scaled)[0][1]
    level, action = get_risk_level_info(prob)
    return prob, level, action

# ============================================================
# 质检分级：四档风险差异化判定
# ============================================================
def quality_decision(category, check_data, original_price, fraud_prob=0.0):
    is_high_value = original_price > 5000
    appearance = check_data.get("appearance", "无痕迹")
    risk_level, _ = get_risk_level_info(fraud_prob)

    if any(k in appearance for k in ["污渍破损", "严重损坏", "漏液", "破裂", "严重污损"]):
        if is_high_value:
            return "送修翻新(买家担责)", round(original_price * 0.6, 1), "⚠️ 高价值商品严重损毁，必为买家责任。建议从买家退款中扣除维修费，修后折价销售。"
        else:
            return "拒收/向买家索赔", 0.0, "⚠️ 商品严重损毁，责任在买家。商家不应承担亏损，建议直接原路拒收，或向平台申诉扣除买家退款。"

    if category == "服装鞋帽":
        tag = check_data.get("tag", "完好")
        odor = check_data.get("odor", "明显")

        if odor == "明显":
            return "拒收/向买家索赔", 0.0, "⚠️ 明显异味或严重穿着痕迹，严重影响二次销售。判定为买家责任，建议拒收或扣除折旧费。"
        if tag == "被剪":
            return "折价清仓(买家担责)", round(original_price * 0.4, 1), "⚠️ 吊牌被剪，无法按新品上架。判定为买家责任，建议折价处理并扣除部分退款。"

        if tag == "完好" and "无痕迹" in appearance and odor == "无":
            return "二次上架", float(original_price), "✅ 商品完好，符合二次上架标准。"
        elif tag == "完好" and "轻微" in appearance:
            if risk_level == "高风险":
                return "买家责任-强制折价", round(original_price * 0.5, 1), "⚠️ 高风险用户退货！瑕疵判定从严，直接折价处理。"
            elif risk_level == "中高风险":
                return "折价处理", round(original_price * 0.7, 1), "🟡 中高风险用户，轻微瑕疵适度从严折价。"
            elif risk_level == "低风险":
                return "熨烫整理后二次上架", round(original_price * 0.8, 1), "🔵 低风险用户，轻微瑕疵小幅折价整理上架。"
            else:
                return "熨烫整理后二次上架", round(original_price * 0.85, 1), "✅ 普通用户轻微褶皱，打理后上架。"
        elif tag in ("缺失", "被剪"):
            return "折价转二手(买家担责)", round(original_price * 0.4, 1), "吊牌缺失或被剪，无法按新品上架。"
        else:
            return "折价转二手", round(original_price * 0.5, 1), "其他瑕疵，折价处理。"

    elif category == "数码电子":
        accessory = check_data.get("accessory", "完整")
        packaging = check_data.get("packaging", "完整")
        func_test = check_data.get("func_test", "异常")

        if func_test == "异常" or accessory == "缺失":
            if is_high_value:
                return "送修翻新(向买家索赔)", round(original_price * 0.6, 1), "⚠️ 高价值数码受损/缺件，必为买家责任。建议扣除保证金用于官方维修。"
            else:
                return "拒收/向买家索赔", 0.0, "⚠️ 中低价值数码受损/缺件。商家不承担亏损，建议拒收或扣除买家部分退款。"
        if packaging == "无包装":
            return "折价转二手(买家担责)", round(original_price * 0.7, 1), "⚠️ 功能正常但无包装，扣除包装折旧费后降级折价。"
        if "无痕迹" in appearance or "全新未拆封" in appearance:
            return "二次上架（需功能检测）", round(original_price * 0.9, 1), "✅ 商品完好，复检后重新上架。"
        else:
            if risk_level == "高风险":
                return "折价转二手", round(original_price * 0.6, 1), "⚠️ 高风险用户，瑕疵从严折价。"
            else:
                return "折价转二手", round(original_price * 0.7, 1), "仅有轻微使用痕迹，折价处理。"

    elif category == "美妆个护":
        seal = check_data.get("seal", "破损")
        packaging = check_data.get("packaging", "完整")
        expiry = check_data.get("expiry", "充足")

        if seal == "破损" or packaging in ("无包装", "破损"):
            return "拒收/买家责任报废", 0.0, "⚠️ 封口破损或包装缺失，存在严重卫生风险。绝不可二次销售，直接拒收或判定买家责任报废。"
        if expiry == "临期/过期":
            return "商家责任报废", 0.0, "⚠️ 临期/过期，属于商家发货质量问题，直接报废并向买家道歉。"
        if seal == "完好" and "无痕迹" in appearance:
            return "二次上架", round(original_price * 0.8, 1), "✅ 未开封且完好，可重新上架。"
        else:
            return "折价转二手", round(original_price * 0.4, 1), "外观有轻微瑕疵，折价处理。"

    elif category == "食品生鲜":
        if "严重污损" in appearance or "漏液" in appearance:
            return "买家责任-强制报废", 0.0, "⚠️ 买家保存不当导致变质/破损，直接报废并向平台申诉扣款。"
        return "商家责任报废", 0.0, "⚠️ 生鲜类退货，为保障食品安全，无论责任归属，一律强制报废（若为商家质量问题则退款赔偿）。"

    elif category == "母婴用品":
        packaging = check_data.get("packaging", "破损")
        cert = check_data.get("cert", "破损")
        if packaging != "完整" or cert != "完好":
            return "拒收/买家责任报废", 0.0, "⚠️ 母婴用品包装破损或防伪损坏，存在重大安全隐患。直接拒收或报废，绝不二次销售。"
        if "无痕迹" in appearance:
            return "二次上架（严格复检）", round(original_price * 0.8, 1), "✅ 完好无损，经安全复检后可重新上架。"
        else:
            return "折价转二手(买家担责)", round(original_price * 0.4, 1), "⚠️ 有使用痕迹，判定买家责任，折价处理。"

    elif category == "家居日用":
        accessory = check_data.get("accessory", "缺失")
        packaging = check_data.get("packaging", "破损")
        odor = check_data.get("odor", "明显")
        if odor == "明显" or "严重" in appearance:
            return "拒收/向买家索赔", 0.0, "⚠️ 严重异味或污损，无法二次销售。判定为买家责任，建议拒收。"
        if is_high_value and (accessory == "缺失" or packaging != "完整"):
            return "折价清仓(买家担责)", round(original_price * 0.5, 1), "⚠️ 高价值家居用品缺件/无包装，扣除买家部分退款后折价处理。"
        if "无痕迹" in appearance and accessory == "完整":
            return "二次上架", round(original_price * 0.9, 1), "✅ 商品完好，重新上架。"
        else:
            return "折价转二手", round(original_price * 0.6, 1), "轻微使用痕迹，折价销售。"

    return "需人工复核", 0.0, "未匹配到对应规则，转人工审核。"

# ============================================================
# 页面主体
# ============================================================
st.set_page_config(page_title="退货逆向物流智能决策系统", layout="wide")
st.title("退货逆向物流智能决策系统")
st.caption("数据驱动 + 规则决策：预测欺诈概率 → 拦截或放行 → 品类质检分级，风险分段全链路展示")

history_df = build_history()
model, scaler = train_model(history_df)

# 初始化会话状态，用来跨Tab传递风控结果
if "fraud_prob" not in st.session_state:
    st.session_state.fraud_prob = None
if "risk_level" not in st.session_state:
    st.session_state.risk_level = None
if "risk_action" not in st.session_state:
    st.session_state.risk_action = None

tab1, tab2, tab3, tab4 = st.tabs(["智能风控（预测）", "质检分级（品类专属）", "规则与指标说明", "模型信息"])

# Tab1 风控预测
with tab1:
    st.header("退货申请欺诈概率预测")
    col1, col2, col3 = st.columns(3)
    with col1:
        phone = st.text_input("买家手机号", value="13800001111", key="t1_phone")
    with col2:
        address = st.text_input("收货地址", value="A市B区阳光小区1栋", key="t1_address")
    with col3:
        tracking = st.text_input("退货物流单号", value="SF1000000001", key="t1_tracking")

    btn_col1, btn_col2 = st.columns([1,1])
    with btn_col1:
        if st.button("预测欺诈概率", type="primary", key="btn_predict_fraud_t1"):
            prob, level, action = predict_fraud_probability(phone, address, tracking, history_df, model, scaler)
            st.session_state.fraud_prob = prob
            st.session_state.risk_level = level
            st.session_state.risk_action = action

            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("欺诈概率", f"{prob:.1%}")
            with col_b:
                if level == "高风险":
                    st.error(f"🔴 {level}")
                elif level == "中高风险":
                    st.warning(f"🟡 {level}")
                elif level == "低风险":
                    st.info(f"🔵 {level}")
                else:
                    st.success(f"🟢 {level}")
            st.write(f"**建议动作**：{action}")

            feats = extract_features(phone, address, tracking, history_df)
            st.dataframe(pd.DataFrame([{
                "手机号历史欺诈次数": feats[0],
                "地址关联手机号数": feats[1],
                "单号是否复用": "是" if feats[2] == 1 else "否",
                "手机号总退货次数": feats[3],
            }]), use_container_width=True)
    with btn_col2:
        if st.button("清除风控记录", key="btn_clear_risk"):
            st.session_state.fraud_prob = None
            st.session_state.risk_level = None
            st.session_state.risk_action = None
            st.success("✅ 风控记录已清空，请重新预测")

# Tab2 质检分级（自动读取风控结果）
with tab2:
    st.header("回仓退货件质检分级")
    category = st.selectbox("1. 请先选择商品品类（系统将动态渲染指标）",
                            ["服装鞋帽", "数码电子", "美妆个护", "食品生鲜", "母婴用品", "家居日用"],
                            key="t2_category")

    st.write("---")
    st.write("2. 录入当前品类专属质检指标")
    check_data = {}

    if category == "服装鞋帽":
        appearance_options = ["全新无痕迹", "轻微褶皱", "明显穿着痕迹", "污渍破损"]
    elif category == "数码电子":
        appearance_options = ["全新未拆封", "轻微使用痕迹", "明显划痕/磕碰", "严重损坏/碎屏"]
    elif category == "美妆个护":
        appearance_options = ["全新未开封", "包装轻微挤压", "已开封/有使用痕迹", "漏液/膏体破损"]
    elif category == "家居日用":
        appearance_options = ["全新未使用", "轻微试摆痕迹", "明显使用痕迹", "破裂/污损"]
    else:
        appearance_options = ["无痕迹", "轻微痕迹", "严重污损"]

    check_data["appearance"] = st.selectbox(f"外观检查（当前品类：{category}）", appearance_options, key="t2_appearance")

    if category == "服装鞋帽":
        col1, col2, col3 = st.columns(3)
        check_data["tag"] = col1.selectbox("吊牌状态", ["完好", "缺失", "被剪"], key="t2_c_tag")
        check_data["odor"] = col2.selectbox("异味", ["无", "轻微", "明显"], key="t2_c_odor")
        check_data["wash"] = col3.selectbox("洗涤标签", ["完好", "缺失"], key="t2_c_wash")
    elif category == "数码电子":
        col1, col2, col3 = st.columns(3)
        check_data["accessory"] = col1.selectbox("配件完整", ["完整", "缺失"], key="t2_d_acc")
        check_data["packaging"] = col2.selectbox("原包装", ["完整", "破损", "无包装"], key="t2_d_pack")
        check_data["func_test"] = col3.selectbox("功能测试", ["正常", "异常"], key="t2_d_func")
    elif category == "美妆个护":
        col1, col2, col3 = st.columns(3)
        check_data["seal"] = col1.selectbox("封口状态", ["完好", "破损"], key="t2_m_seal")
        check_data["packaging"] = col2.selectbox("外包装", ["完整", "破损", "无包装"], key="t2_m_pack")
        check_data["expiry"] = col3.selectbox("保质期状态", ["充足", "临期/过期"], key="t2_m_exp")
    elif category == "母婴用品":
        col1, col2 = st.columns(2)
        check_data["packaging"] = col1.selectbox("外包装", ["完整", "破损", "无包装"], key="t2_b_pack")
        check_data["cert"] = col2.selectbox("安全认证标识", ["完好", "破损"], key="t2_b_cert")
    elif category == "家居日用":
        col1, col2, col3 = st.columns(3)
        check_data["accessory"] = col1.selectbox("配件完整", ["完整", "缺失"], key="t2_h_acc")
        check_data["packaging"] = col2.selectbox("外包装", ["完整", "破损", "无包装"], key="t2_h_pack")
        check_data["odor"] = col3.selectbox("异味", ["无", "轻微", "明显"], key="t2_h_odor")

    st.write("---")
    st.write("3. 录入财务指标")
    original_price = st.number_input("原售价（元）", min_value=0.0, value=299.0, step=100.0, max_value=100000.0, key="t2_price")

    # 自动读取风控结果
    if st.session_state.fraud_prob is not None:
        fraud_prob = st.session_state.fraud_prob
        risk_level = st.session_state.risk_level
        risk_action = st.session_state.risk_action
        st.info(f"✅ 已自动带入风控结果：欺诈概率 {fraud_prob:.1%}，{risk_level}｜{risk_action}")
    else:
        fraud_prob = 0.0
        risk_level = "未预测"
        st.warning("⚠️ 尚未在【智能风控】Tab 执行预测，默认使用无风险标准进行质检判定。")

    if st.button("生成处置建议", type="primary", key="btn_quality_decision_t2"):
        path, residual, note = quality_decision(category, check_data, original_price, fraud_prob)
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("建议路径", path)
        with col_b:
            st.metric("残值估算（元）", f"{residual}")
        st.markdown(f"**风险分段依据：{risk_level}**")
        if note:
            st.caption(f"💡 {note}")
        st.success(f"**决策依据**：基于【{category}】专属指标、【{original_price}元】价值分级 + 风控分段规则得出。")

with tab3:
    st.header("规则与指标说明")
    st.subheader("品类专属指标对照表")
    st.dataframe(pd.DataFrame([
        {"品类": "服装鞋帽", "专属指标": "吊牌状态、异味、洗涤标签"},
        {"品类": "数码电子", "专属指标": "配件完整、原包装、功能测试"},
        {"品类": "美妆个护", "专属指标": "封口状态、外包装、保质期"},
        {"品类": "食品生鲜", "专属指标": "无（直接报废）"},
        {"品类": "母婴用品", "专属指标": "外包装、安全认证标识"},
        {"品类": "家居日用", "专属指标": "配件完整、外包装、异味"},
    ]), use_container_width=True)
    st.write("**风控分段规则：**")
    st.write("- ≥0.7：高风险 → 拦截退款，人工核验实物；质检从严")
    st.write("- 0.4 ~ 0.69：中高风险 → 延迟退款至回仓核验；质检适度从严")
    st.write("- 0.15 ~ 0.39：低风险 → 正常退款但标记复核；质检小幅从严")
    st.write("- ＜0.15：无风险 → 正常退款，回仓质检按常规标准")

with tab4:
    st.header("模型信息与训练数据")
    st.write("风控层使用逻辑回归模型，基于内置的模拟历史数据训练。")
    with st.expander("查看历史训练数据"):
        st.dataframe(history_df, use_container_width=True)